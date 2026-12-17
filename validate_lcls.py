"""Compare a source-resolved LCLS candidate using a physics ladder."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import cheetah
from cheetah.utils.bmadx import cheetah_to_bmad_coords
from validate_injector import (
    SWITCHES, moments, plot_phase_space, sha256, source_hashes, verify_bmad_libraries,
)
from validate_l0a import RMS_LIMITS, read_bmad


def physical(particles, energy, mass):
    value = particles.copy()
    momentum = np.sqrt(energy**2 - mass**2)
    value[..., 5] = energy + particles[..., 5] * momentum
    return value


def error_metrics(actual, expected):
    error = actual - expected
    rms = np.sqrt(np.mean(error**2, axis=1))
    maximum = np.max(np.abs(error), axis=1)
    passed = np.all(rms <= RMS_LIMITS, axis=1) & np.all(maximum <= 5 * RMS_LIMITS, axis=1)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite particle residual")
    return rms, maximum, passed


def plot_validation_checkpoints(output, case, points, bmad, cheetah_particles, checkpoints):
    for checkpoint in dict.fromkeys(checkpoints):
        matches = [i for i, point in enumerate(points) if point["name"] == checkpoint]
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous plot checkpoint: {checkpoint}")
        i = matches[0]
        plot_phase_space(
            output / f"phase_space_{case}_{checkpoint}.png",
            bmad[i], cheetah_particles[i],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True, help="directory made by convert_lcls.py")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--csr-bins", type=int, default=64)
    parser.add_argument("--csr-steps", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.csr_bins < 8 or args.csr_steps != 1:
        parser.error("CSR bins must be at least 8; only one step per source piece is supported")
    root = args.lcls_root.resolve()
    candidate = args.candidate.resolve()
    config = json.loads((candidate / "conversion.json").read_text())
    if config["scope"] not in (["CATHODE", "TD11"], ["CATHODE", "END"]):
        raise ValueError(f"Unsupported candidate scope: {config['scope']}")
    end = config["scope"][1]
    model_path = candidate / f"cathode_{end.lower()}_candidate.json"
    if sha256(model_path) != config["provenance"]["model_sha256"]:
        raise ValueError("Candidate model hash does not match its conversion report")
    if source_hashes(root / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]:
        raise ValueError("LCLS Bmad source files changed since conversion")
    if source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source changed since conversion")
    os.environ["LCLS_LATTICE"] = str(root)
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if package["version"] != config["provenance"]["bmad_version"] or library_hashes != config["provenance"]["bmad_package_shared_library_sha256"]:
        raise ValueError("Bmad package differs from the converter's reference")
    torch.set_num_threads(1)
    from pytao import Tao

    tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
    if str(library) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("The requested Tao library is not mapped")
    segment = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    aligned = config["alignment"]
    splits = config["csr_split_points"]
    if len(segment.elements) != len(aligned) or len(segment.elements) != len(splits):
        raise ValueError("Candidate alignment does not match its elements")
    data = np.load(args.input, allow_pickle=False)
    particles, charges = data["input"], data["charge"]
    if particles.ndim != 2 or particles.shape[1] != 7 or charges.shape != (len(particles),):
        raise ValueError("Unexpected input particle shape")
    if not np.isfinite(particles).all() or not np.isfinite(charges).all() or np.any(charges <= 0):
        raise ValueError("Invalid input particles or charge weights")
    if len(particles) < args.csr_bins:
        raise ValueError("CSR bin count exceeds the particle count")
    energy = tao.ele_gen_attribs("CATHODE")["E_TOT"]
    beam = cheetah.ParticleBeam(
        particles=torch.from_numpy(particles.copy()),
        energy=torch.tensor(energy, dtype=torch.float64),
        particle_charges=torch.from_numpy(charges.copy()),
        dtype=torch.float64,
    )
    coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    input_path = output / "input.bmad"
    np.savetxt(
        input_path, coords.numpy(), fmt="%.17g",
        header=f"species = electron\np0c = {p0c.item():.17g}\nstate = alive\ncharge_tot = {charges.sum():.17g}\n! x px y py z pz",
        comments="#",
    )
    cavities = [e for e in segment.elements if isinstance(e, cheetah.Cavity)]
    thin_wakes = [e for e in segment.elements if isinstance(e, cheetah.LongitudinalWake)]
    for cavity in cavities:
        name = cavity.name.upper()
        tao.cmd(f"set ele {name} n_rf_steps = {cavity.num_steps}")
    rf_grid = {}
    source_heads = [
        tao.ele_head(str(int(i)))
        for i in tao.lat_list(f"CATHODE:{end}", "ele.ix_ele")
    ]
    for cavity in cavities:
        name = cavity.name.upper()
        if tao.ele_gen_attribs(name)["N_RF_STEPS"] != cavity.num_steps:
            raise ValueError(f"RF grid mismatch at physical cavity {name}")
        relevant = [h for h in source_heads if h["name"].startswith(name + "#")]
        for head in relevant:
            steps = tao.ele_gen_attribs(str(head["ix_ele"]))["N_RF_STEPS"]
            if steps != cavity.num_steps:
                raise ValueError(f"RF grid mismatch at {head['name']}")
            rf_grid[head["name"]] = steps
    for command in (
        "set global lattice_calc_on = F",
        f"set beam_init position_file = {input_path}",
        f"set beam_init n_particle = {beam.num_particles}",
        "set beam_init n_bunch = 1",
        "set beam_init track_start = CATHODE",
        f"set beam_init track_end = {end}",
        "set beam saved_at = *",
        "set beam always_reinit = F",
    ):
        tao.cmd(command)
    for switch in SWITCHES:
        tao.cmd(f"set bmad_com {switch} = F")
    selected = [i for i, point in enumerate(aligned) if point is not None]
    points = [aligned[i] for i in selected]
    arrays = {"input": particles, "charges": charges}
    cases = {}
    signal_checks = {}
    initial_bmad = tao.cmd("show bmad_com")
    csr_method_audit = {}
    space_charge_settings = None
    for command in (
        "set ele * space_charge_method = off",
        "set ele * csr_method = 1_dim",
        f"set space_charge_com n_bin = {args.csr_bins}",
        "set space_charge_com particle_bin_span = 2",
        "set space_charge_com n_shield_images = 0",
        "set space_charge_com ds_track_step = 0.1",
    ):
        tao.cmd(command)
    # Bmad's super-slaves inherit this attribute from their lord. A common
    # step larger than every source piece requests one interval per piece.
    csr_step = 1 + max(head["s"] - head["s_start"] for head in source_heads)
    csr_expected = {}
    for head in source_heads:
        length = head["s"] - head["s_start"]
        methods = tao.ele_methods(str(head["ix_ele"]))
        if length > 0 and "csr_method" in methods and head["key"] != "Taylor":
            tao.cmd(f"set ele {head['ix_ele']} csr_ds_step = {csr_step:.17g}")
            csr_expected[str(head["ix_ele"])] = csr_step

    for name, wake_on, csr_on in (
        ("off", False, False), ("wake", True, False),
        ("csr", False, True), ("both", True, True),
    ):
        if name != "off" and not cases["off"]["passed"]:
            break
        tao.cmd(f"set bmad_com sr_wakes_on = {'T' if wake_on else 'F'}")
        tao.cmd(f"set bmad_com csr_and_space_charge_on = {'T' if csr_on else 'F'}")
        for cavity in cavities:
            cavity.wake = wake_on and cavity.wake_modes is not None
        for wake in thin_wakes:
            wake.wake = wake_on
        print(f"Tracking {name}: Bmad CATHODE to {end}", flush=True)
        tao.track_beam(use_progress_bar=False)
        effective = tao.cmd("show bmad_com")
        for index, expected_step in csr_expected.items():
            methods = tao.ele_methods(index)
            if methods["csr_method"].lower().replace("_", "") != "1dim" or methods["space_charge_method"].lower() != "off":
                raise ValueError(f"Unexpected CSR or space-charge method at {index}: {methods}")
            actual_step = tao.ele_gen_attribs(index)["CSR_DS_STEP"]
            if not np.isclose(actual_step, expected_step, rtol=1e-10, atol=1e-12):
                raise ValueError(f"CSR step mismatch at {index}: {actual_step} != {expected_step}")
            if name == "off":
                csr_method_audit[index] = {
                    "csr_method": methods["csr_method"],
                    "space_charge_method": methods["space_charge_method"],
                    "csr_ds_step_m": actual_step,
                }
        if name == "off":
            space_charge_settings = tao.cmd("show space_charge_com")
        bmad_values, bmad_energy = [], []
        for point in points:
            values, _, ref_energy, _ = read_bmad(tao, str(point["index"]), beam)
            bmad_values.append(values)
            bmad_energy.append(ref_energy)
        bmad_values = np.stack(bmad_values)
        bmad_energy = np.array(bmad_energy)
        np.testing.assert_allclose(bmad_values[0], particles[:, :6], rtol=1e-10, atol=1e-13)
        print(f"Tracking {name}: Cheetah CATHODE to {end}", flush=True)
        iterator = (
            segment.beam_along_segment_with_csr(beam, args.csr_bins, args.csr_steps, splits)
            if csr_on else segment.beam_along_segment_generator(beam)
        )
        cheetah_values, cheetah_energy = [], []
        with torch.no_grad():
            next(iterator)
            for index, outgoing in enumerate(iterator):
                if index not in selected:
                    continue
                if outgoing.num_particles != beam.num_particles:
                    raise ValueError(f"Cheetah particle count changed at {aligned[index]}")
                np.testing.assert_allclose(outgoing.particle_charges.numpy(), charges, rtol=1e-12, atol=0)
                if not torch.all(outgoing.survival_probabilities == 1):
                    raise ValueError(f"Cheetah lost particles at {aligned[index]}")
                cheetah_values.append(outgoing.particles[:, :6].numpy().copy())
                cheetah_energy.append(outgoing.energy.item())
        cheetah_values = np.stack(cheetah_values)
        cheetah_energy = np.array(cheetah_energy)
        mass = beam.species.mass_eV.item()
        bmad_physical = physical(bmad_values, bmad_energy[:, None], mass)
        cheetah_physical = physical(cheetah_values, cheetah_energy[:, None], mass)
        rms, maximum, passed = error_metrics(cheetah_physical, bmad_physical)
        arrays[f"bmad_{name}"] = bmad_values
        arrays[f"cheetah_{name}"] = cheetah_values
        arrays[f"bmad_energy_{name}"] = bmad_energy
        arrays[f"cheetah_energy_{name}"] = cheetah_energy
        first = int(np.flatnonzero(~passed)[0]) if not np.all(passed) else None
        cases[name] = {
            "passed": bool(np.all(passed)),
            "first_failure": points[first] if first is not None else None,
            "effective_bmad_com": effective,
            "per_exit": [
                {
                    **point,
                    "rms": rms[i].tolist(),
                    "maximum": maximum[i].tolist(),
                    "passed": bool(passed[i]),
                    "bmad_moments": moments(bmad_values[i], charges),
                    "cheetah_moments": moments(cheetah_values[i], charges),
                }
                for i, point in enumerate(points)
            ],
        }
        checkpoints = ("CATHODE", "ZLIN00", "L0AWAKE", "BC1CEND", "TD11", end)
        if end == "END":
            checkpoints += ("BEGUNDH", "HXRSTART")
        plot_validation_checkpoints(
            output, name, points, bmad_values, cheetah_values, checkpoints
        )
        if name != "off":
            off_bmad = physical(arrays["bmad_off"], arrays["bmad_energy_off"][:, None], mass)
            off_cheetah = physical(arrays["cheetah_off"], arrays["cheetah_energy_off"][:, None], mass)
            bmad_signal = bmad_physical - off_bmad
            cheetah_signal = cheetah_physical - off_cheetah
            signal_rms, signal_max, signal_pass = error_metrics(cheetah_signal, bmad_signal)
            signal_rms_ev = float(np.sqrt(np.mean(bmad_signal[-1, :, 5]**2)))
            signal_checks[name] = {
                "passed": bool(np.all(signal_pass) and signal_rms_ev > 1e-3),
                "end_bmad_energy_signal_rms_eV": signal_rms_ev,
                "end_signal_error_rms": signal_rms[-1].tolist(),
                "end_signal_error_maximum": signal_max[-1].tolist(),
            }
        np.savez_compressed(output / "particles.npz", **arrays)
        (output / "partial-report.json").write_text(json.dumps({
            "scope": ["CATHODE", end],
            "status": "incomplete comparison ladder",
            "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
            "cases": cases,
            "signal_checks": signal_checks,
        }, indent=2, allow_nan=False) + "\n")
    passed = len(cases) == 4 and all(case["passed"] for case in cases.values()) and all(item["passed"] for item in signal_checks.values())
    report = {
        "scope": ["CATHODE", end],
        "passed": passed,
        "status": "comparison ladder; convergence is not established",
        "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
        "rms_limits": RMS_LIMITS.tolist(),
        "max_limits": (5 * RMS_LIMITS).tolist(),
        "case_order": ["off", "wake", "csr", "both"],
        "initial_bmad_com": initial_bmad,
        "effective_space_charge_com": space_charge_settings,
        "element_csr_methods": csr_method_audit,
        "csr_bins": args.csr_bins,
        "csr_steps_per_source_piece": args.csr_steps,
        "bmad_requested_csr_ds_step_m": csr_step,
        "rf_divisor": config["rf_divisor"],
        "wake_bins": config["wake_bins"],
        "wake_conventions": sorted({element.wake_convention for element in (*cavities, *thin_wakes)}),
        "particle_identity": "Array order; input coordinates checked at CATHODE. Tao bunch1 does not expose particle IDs.",
        "twiss_convention": "Charge-magnitude weighted projected population covariance of (x, px/p0) and (y, py/p0); dispersion included.",
        "bmad_slave_rf_steps": rf_grid,
        "cases": cases,
        "signal_checks": signal_checks,
        "provenance": {
            "bmad_version": package["version"],
            "bmad_build": package["build"],
            "tao_library": str(library),
            "bmad_package_shared_library_sha256": library_hashes,
            "lcls_bmad_source_sha256": config["provenance"]["lcls_bmad_source_sha256"],
            "cheetah_python_source_sha256": config["provenance"]["cheetah_python_source_sha256"],
            "candidate_sha256": sha256(model_path),
            "input_sha256": sha256(args.input),
            "runner_sha256": sha256(Path(__file__)),
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (output / "partial-report.json").unlink(missing_ok=True)
    print(json.dumps({"passed": passed, "cases": {name: {"passed": value["passed"], "first_failure": value["first_failure"]} for name, value in cases.items()}, "signal_checks": signal_checks}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
