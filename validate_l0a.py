"""Compare LCLS nonlinear transport and longitudinal wakes through L0A."""

import argparse
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import torch

import cheetah
from cheetah.latticejson import save_cheetah_model
from cheetah.utils.bmadx import bmad_to_cheetah_coords, cheetah_to_bmad_coords
from validate_injector import (
    SWITCHES, moments, plot_phase_space, sha256, source_hashes, verify_bmad_libraries,
)

POINTS = ("CATHODE", "ZLIN00", "L0AWAKE")
# Coordinates x [m], px/p0, y [m], py/p0, tau [m], energy [eV].
RMS_LIMITS = np.array([1e-8, 1e-9, 1e-8, 1e-9, 1e-9, 10.0])


def wake_modes(path, *, scale_with_length=True):
    text = re.sub(r"!.*", "", path.read_text())
    rows = re.findall(r"longitudinal\s*=\s*\{([^}]+)\}", text)
    modes = []
    for row in rows:
        fields = [value.strip() for value in row.split(",")]
        if len(fields) != 5 or fields[4].lower() != "none":
            raise ValueError(f"Unsupported wake mode in {path}")
        modes.append([float(value) for value in fields[:4]])
    maximum = re.search(r"z_max\s*=\s*([\d.eE+-]+)", text)
    expected_scale = "T" if scale_with_length else "F"
    if not modes or maximum is None or not re.search(rf"scale_with_length\s*=\s*{expected_scale}\b", text, re.I):
        raise ValueError(f"Unexpected monopole wake or length scaling in {path}")
    return np.array(modes), float(maximum[1])


def read_bmad(tao, point, beam):
    head = tao.ele_head(point)
    index = str(head["ix_ele"])
    state = tao.bunch1(index, "state")
    if len(state) != beam.num_particles or not np.all(state == 1):
        raise ValueError(f"Missing or lost particles at {point}")
    np.testing.assert_allclose(
        tao.bunch1(index, "charge"), beam.particle_charges.numpy(), rtol=1e-12, atol=0
    )
    coords = np.stack(
        [tao.bunch1(index, key) for key in ("x", "px", "y", "py", "z", "pz")],
        axis=-1,
    )
    p0c = tao.bunch1(index, "p0c")
    np.testing.assert_allclose(p0c, p0c[0], rtol=1e-14)
    particles, energy = bmad_to_cheetah_coords(
        torch.from_numpy(coords),
        torch.tensor(p0c[0], dtype=torch.float64),
        beam.species.mass_eV,
    )
    return particles[:, :6].numpy(), coords, float(energy), float(p0c[0])


def metrics(error, p0c):
    physical = error.copy()
    physical[:, 5] *= p0c
    rms = np.sqrt(np.mean(physical**2, axis=0))
    maximum = np.max(np.abs(physical), axis=0)
    return {
        "rms": rms.tolist(),
        "maximum": maximum.tolist(),
        "passed": bool(np.isfinite(physical).all() and np.all(rms <= RMS_LIMITS) and np.all(maximum <= 5 * RMS_LIMITS)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="particles.npz from validate_injector.py")
    parser.add_argument("--rf-steps", type=int, required=True, help="L0A active-body steps in both codes")
    parser.add_argument("--wake-bins", type=int, default=131072)
    parser.add_argument(
        "--wake-convention", choices=("bmad", "bmad_20260508"), default="bmad",
        help="use bmad_20260508 only to reproduce the observed Bmad wake normalization",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rf_steps < 2 or args.wake_bins < 4:
        parser.error("--rf-steps must be at least 2 and --wake-bins at least 4")
    root = args.lcls_root.resolve()
    prefix = args.bmad_prefix.resolve()
    init = root / "bmad/models/cu_hxr/tao.init"
    lattice = root / "bmad/models/cu_hxr/cu_hxr.lat.bmad"
    wake_file = root / "bmad/wakefields/longitudinal_wakes_sband.bmad"
    library, package, library_hashes = verify_bmad_libraries(prefix)
    os.environ["LCLS_LATTICE"] = str(root)
    torch.set_num_threads(1)
    from pytao import Tao

    tao = Tao(init_file=str(init), noplot=True, so_lib=str(library))
    if str(library) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("The requested Tao library is not mapped")
    initial_bmad = tao.cmd("show bmad_com")
    initial_beam = tao.cmd("show beam")
    initial_space_charge = tao.cmd("show space_charge_com")
    reference = [tao.ele_head(point) for point in POINTS]
    source_rf = tao.ele_gen_attribs("L0A")
    original_steps = int(source_rf["N_RF_STEPS"])
    if source_rf["CAVITY_TYPE"] != "Traveling_Wave" or source_rf["FRINGE_TYPE"] != "Full":
        raise ValueError("Unexpected L0A cavity or fringe type")
    for name in ("SOL2", "YC02", "XC02", "YC03", "XC03"):
        attrs = tao.ele_gen_attribs(name)
        if attrs["L"] != 0 or any(attrs.get(key, 0) != 0 for key in ("KS", "KICK", "HKICK", "VKICK")):
            raise ValueError(f"Active internal element requires explicit tracking: {name}")
    source_modes, z_max = wake_modes(wake_file)
    base = tao.ele_wake("L0A", "base")
    actual_modes = tao.ele_wake("L0A", "sr_long_table")
    if not base["sr%scale_with_length"] or base["sr%amp_scale"] != 1 or base["sr%z_scale"] != 1:
        raise ValueError("Unsupported L0A wake scaling")
    if tao.ele_wake("L0A", "sr_trans_table") or tao.ele_wake("L0A", "lr_mode_table"):
        raise ValueError("L0A has unsupported transverse or long-range wake modes")
    np.testing.assert_allclose(np.array([row[:4] for row in actual_modes]), source_modes, rtol=1e-8)
    np.testing.assert_allclose(base["sr%z_max"], z_max, rtol=1e-12)
    if any(row[4] != "none" for row in actual_modes):
        raise ValueError("Unsupported azimuthal wake mode")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        segment = cheetah.Segment.from_bmad(str(lattice), dtype=torch.float64).flattened().subcell("cathode", "l0awake")
    for element in segment.elements:
        if isinstance(element, (cheetah.Drift, cheetah.Solenoid)):
            element.tracking_method = "drift_kick_drift"
        elif not isinstance(element, (
            cheetah.Marker, cheetah.Multipole, cheetah.HorizontalCorrector,
            cheetah.VerticalCorrector, cheetah.Cavity,
        )):
            raise ValueError(f"Unsupported pre-L0A element: {element.name}: {type(element).__name__}")
    cavity = segment.l0a
    if not isinstance(cavity, cheetah.Cavity):
        raise ValueError("L0A was not converted as a cavity")
    np.testing.assert_allclose(cavity.length.item(), source_rf["L"], rtol=0, atol=1e-12)
    cavity.voltage = torch.tensor(source_rf["VOLTAGE"], dtype=torch.float64)
    cavity.phase = torch.tensor(-360 * source_rf["PHI0"], dtype=torch.float64)
    cavity.frequency = torch.tensor(source_rf["RF_FREQUENCY"], dtype=torch.float64)
    cavity.active_length = torch.tensor(source_rf["L_ACTIVE"], dtype=torch.float64)
    cavity.cavity_type = "traveling_wave"
    cavity.tracking_method = "drift_kick_drift"
    cavity.num_steps = args.rf_steps
    cavity.wake_modes = torch.from_numpy(source_modes)
    cavity.wake_z_max = torch.tensor(z_max, dtype=torch.float64)
    cavity.wake_scale_with_length = True
    cavity.wake_convention = args.wake_convention
    cavity.wake_num_bins = args.wake_bins
    cavity.wake = True
    source_input = np.load(args.input, allow_pickle=False)
    particles = source_input["input"]
    charges = source_input["charge"]
    if particles.ndim != 2 or particles.shape[1] != 7 or charges.shape != (len(particles),):
        raise ValueError("Unexpected input particle shape")
    if not np.isfinite(particles).all() or not np.isfinite(charges).all() or np.any(charges <= 0):
        raise ValueError("Input particles and charge weights must be finite and positive")
    energy = tao.ele_gen_attribs("CATHODE")["E_TOT"]
    beam = cheetah.ParticleBeam(
        particles=torch.from_numpy(particles.copy()),
        energy=torch.tensor(energy, dtype=torch.float64),
        particle_charges=torch.from_numpy(charges.copy()),
        dtype=torch.float64,
    )
    coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
    roundtrip, _ = bmad_to_cheetah_coords(coords, p0c, beam.species.mass_eV)
    np.testing.assert_allclose(roundtrip.numpy(), particles, rtol=1e-12, atol=1e-14)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    input_path = output / "input.bmad"
    np.savetxt(
        input_path, coords.numpy(), fmt="%.17g",
        header=f"species = electron\np0c = {p0c.item():.17g}\nstate = alive\ncharge_tot = {charges.sum():.17g}\n! x px y py z pz",
        comments="#",
    )
    model_path = output / "l0a_candidate.json"
    save_cheetah_model(segment, str(model_path), info="Preliminary L0A wake model; see report")
    tao.cmd(f"set ele L0A n_rf_steps = {args.rf_steps}")
    slave_steps = {
        tao.ele_head(str(int(i)))["name"]: int(tao.ele_gen_attribs(str(int(i)))["N_RF_STEPS"])
        for i in tao.lat_list("lcavity::L0A*", "ele.ix_ele")
        if tao.ele_head(str(int(i)))["name"].startswith("L0A#")
    }
    if not slave_steps or any(value != args.rf_steps for value in slave_steps.values()):
        raise ValueError(f"RF step count did not propagate to all L0A slaves: {slave_steps}")
    for command in (
        "set global lattice_calc_on = F",
        f"set beam_init position_file = {input_path}",
        f"set beam_init n_particle = {beam.num_particles}",
        "set beam_init n_bunch = 1",
        "set beam_init track_start = CATHODE",
        "set beam_init track_end = L0AWAKE",
        "set beam saved_at = CATHODE,ZLIN00,L0AWAKE",
        "set beam always_reinit = F",
    ):
        tao.cmd(command)
    for switch in SWITCHES:
        tao.cmd(f"set bmad_com {switch} = F")
    arrays = {"input": particles, "charges": charges}
    results = {}
    for label, wake_on in (("off", False), ("wake", True)):
        tao.cmd(f"set bmad_com sr_wakes_on = {'T' if wake_on else 'F'}")
        effective = tao.cmd("show bmad_com")
        tao.track_beam(use_progress_bar=False)
        bmad = {point: read_bmad(tao, point, beam) for point in POINTS}
        np.testing.assert_allclose(bmad["CATHODE"][0], particles[:, :6], rtol=1e-10, atol=1e-13)
        cavity.wake = wake_on
        outgoing = beam
        cheetah_points = {}
        with torch.no_grad():
            for element in segment.elements:
                outgoing = element(outgoing)
                if element.name.upper() in POINTS:
                    cheetah_points[element.name.upper()] = outgoing
        if set(cheetah_points) != set(POINTS):
            raise ValueError("Missing Cheetah checkpoint")
        if label == "wake":
            restored = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
            with torch.no_grad():
                np.testing.assert_allclose(
                    restored(beam).particles.numpy(),
                    cheetah_points["L0AWAKE"].particles.numpy(),
                    rtol=1e-12, atol=1e-14,
                )
        result_points = {}
        for point in POINTS:
            expected, source_coords, reference_energy, reference_p0c = bmad[point]
            actual = cheetah_points[point]
            np.testing.assert_allclose(actual.energy.item(), reference_energy, rtol=1e-12)
            values = actual.particles[:, :6].numpy()
            point_metrics = metrics(values - expected, reference_p0c)
            point_metrics.update({
                "reference_energy_eV": reference_energy,
                "s_m": tao.ele_head(point)["s"],
                "cheetah_moments": moments(values, charges),
                "bmad_moments": moments(expected, charges),
            })
            result_points[point] = point_metrics
            arrays[f"cheetah_{label}_{point}"] = values
            arrays[f"bmad_{label}_{point}"] = expected
            arrays[f"bmad_coordinates_{label}_{point}"] = source_coords
        results[label] = {"effective_bmad_com": effective, "points": result_points}
    for point in POINTS:
        reference_p0c = np.sqrt(results["off"]["points"][point]["reference_energy_eV"] ** 2 - beam.species.mass_eV.item() ** 2)
        signal_bmad = arrays[f"bmad_wake_{point}"] - arrays[f"bmad_off_{point}"]
        signal_cheetah = arrays[f"cheetah_wake_{point}"] - arrays[f"cheetah_off_{point}"]
        results["wake"]["points"][point]["signal_error"] = metrics(signal_cheetah - signal_bmad, reference_p0c)
        results["wake"]["points"][point]["bmad_signal_energy_rms_eV"] = float(np.sqrt(np.mean(signal_bmad[:, 5] ** 2)) * reference_p0c)
        plot_phase_space(output / f"phase_space_{point}.png", arrays[f"bmad_wake_{point}"], arrays[f"cheetah_wake_{point}"])
    np.savez_compressed(output / "particles.npz", **arrays)
    passed = all(
        data["passed"]
        for label in results.values()
        for data in label["points"].values()
    ) and all(data["signal_error"]["passed"] for data in results["wake"]["points"].values()) and results["wake"]["points"]["L0AWAKE"]["bmad_signal_energy_rms_eV"] > 1e-3
    report = {
        "scope": ["CATHODE", "L0AWAKE"],
        "passed": passed,
        "status": "bounded RF and wake comparison, not CSR or full-line validation",
        "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
        "rms_absolute_limits": RMS_LIMITS.tolist(),
        "max_absolute_limits": (5 * RMS_LIMITS).tolist(),
        "physics": "nonlinear transport and optional source L0A longitudinal wake; CSR, space charge, transverse/long-range wakes, radiation, aperture off",
        "initial_bmad_com": initial_bmad,
        "initial_beam": initial_beam,
        "initial_space_charge_com": initial_space_charge,
        "source_rf_steps": original_steps,
        "configured_rf_steps": args.rf_steps,
        "bmad_slave_rf_steps": slave_steps,
        "wake_bins": args.wake_bins,
        "wake_convention": args.wake_convention,
        "wake_modes_per_m": source_modes.tolist(),
        "wake_z_max_m": z_max,
        "source_rf": {key: source_rf[key] for key in ("L", "L_ACTIVE", "VOLTAGE", "PHI0", "RF_FREQUENCY", "FRINGE_TYPE", "CAVITY_TYPE")},
        "import_warning_count": len(caught),
        "results": results,
        "provenance": {
            "bmad_version": package["version"],
            "bmad_build": package["build"],
            "library_path": str(library),
            "bmad_package_shared_library_sha256": library_hashes,
            "cheetah_path": str(Path(cheetah.__file__).resolve()),
            "cheetah_python_source_sha256": source_hashes(Path(cheetah.__file__).parent, "*.py"),
            "lcls_bmad_source_sha256": source_hashes(root / "bmad", "*.bmad"),
            "input_sha256": sha256(args.input),
            "model_sha256": sha256(model_path),
            "runner_sha256": sha256(Path(__file__)),
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": passed, "wake_signal_rms_eV": results["wake"]["points"]["L0AWAKE"]["bmad_signal_energy_rms_eV"], "end": {label: results[label]["points"]["L0AWAKE"] | {"bmad_moments": None, "cheetah_moments": None} for label in results}}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
