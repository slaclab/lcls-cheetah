"""Replay selected downstream wakes from saved Bmad entrance particles."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import cheetah
from cheetah.utils.bmadx import cheetah_to_bmad_coords
from validate_injector import SWITCHES, sha256, source_hashes, verify_bmad_libraries
from validate_l0a import read_bmad
from validate_lcls import physical


CASES = {
    "K21_3C": ("K21_3B#2", (32768, 131072, 524288)),
    "K21_3D": ("K21_3C", (32768, 131072, 524288)),
    "K21_4B": ("K21_4A#3", (32768, 131072, 524288)),
    "K22_1A": ("ZLIN05", (32768, 131072, 524288)),
    "RWWAKE5H": ("HXR50END", (262144, 1048576, 4194304)),
}
DEFAULT_CASES = ("K21_3C", "RWWAKE5H")
LIMITS = np.array([1e-8, 1e-9, 1e-8, 1e-9, 1e-9, 10.0])


def metrics(actual, expected):
    error = actual - expected
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite replay residual")
    rms = np.sqrt(np.mean(error**2, axis=0))
    maximum = np.max(np.abs(error), axis=0)
    return {
        "rms": rms.tolist(),
        "maximum": maximum.tolist(),
        "passed": bool(np.all(rms <= LIMITS) and np.all(maximum <= 5 * LIMITS)),
    }


def point_index(report, name):
    points = report["cases"]["wake"]["per_exit"]
    matches = [index for index, point in enumerate(points) if point["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one saved checkpoint for {name}, got {matches}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append", help="case to replay; may be repeated")
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--wake", choices=("off", "on"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.worker is None) != (args.wake is None):
        parser.error("--worker and --wake must be provided together")
    root = args.lcls_root.resolve()
    model_path = args.candidate.resolve() / "cathode_end_candidate.json"
    config = json.loads((model_path.parent / "conversion.json").read_text())
    report = json.loads((args.run / "report.json").read_text())
    if config["scope"] != ["CATHODE", "END"] or report["scope"] != config["scope"]:
        raise ValueError("Expected an END model and full-line comparison")
    if sha256(model_path) != config["provenance"]["model_sha256"] or sha256(model_path) != report["provenance"]["candidate_sha256"]:
        raise ValueError("Candidate model does not match the saved comparison")
    if source_hashes(root / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]:
        raise ValueError("LCLS source differs from conversion")
    if source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source differs from conversion")
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if package["version"] != config["provenance"]["bmad_version"] or library_hashes != config["provenance"]["bmad_package_shared_library_sha256"]:
        raise ValueError("Bmad package differs from conversion")
    os.environ["LCLS_LATTICE"] = str(root)
    torch.set_num_threads(1)
    output = args.output.resolve()
    data = np.load(args.run / "particles.npz", allow_pickle=False)

    if args.worker:
        from pytao import Tao

        name, start = args.worker, CASES[args.worker][0]
        index = point_index(report, start)
        values = data["bmad_wake"][index]
        charges = data["charges"]
        if values.shape != (len(charges), 6) or not np.isfinite(values).all() or not np.isfinite(charges).all() or np.any(charges <= 0):
            raise ValueError("Invalid saved particles or charge weights")
        energy = float(data["bmad_energy_wake"][index])
        particles = np.column_stack((values, np.ones(len(values))))
        beam = cheetah.ParticleBeam(
            torch.from_numpy(particles), torch.tensor(energy, dtype=torch.float64),
            torch.from_numpy(charges.copy()), dtype=torch.float64,
        )
        coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
        input_path = output / f"{name}-{args.wake}-input.bmad"
        np.savetxt(
            input_path, coords.numpy(), fmt="%.17g",
            header=f"species = electron\np0c = {p0c.item():.17g}\nstate = alive\ncharge_tot = {charges.sum():.17g}\n! x px y py z pz",
            comments="#",
        )
        tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
        if str(library) not in Path("/proc/self/maps").read_text():
            raise RuntimeError("The requested Tao library is not mapped")
        if name.startswith(("K21_", "K22_")):
            model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
            cavity = next(element for element in model.elements if element.name.upper() == name)
            tao.cmd(f"set ele {name} n_rf_steps = {cavity.num_steps}")
            if tao.ele_gen_attribs(name)["N_RF_STEPS"] != cavity.num_steps:
                raise ValueError("Bmad cavity RF grid differs from the model")
        for command in (
            "set global lattice_calc_on = F",
            f"set beam_init position_file = {input_path}",
            f"set beam_init n_particle = {len(charges)}",
            "set beam_init n_bunch = 1",
            f"set beam_init track_start = {start}",
            f"set beam_init track_end = {name}",
            "set beam saved_at = *",
            "set beam always_reinit = F",
        ):
            tao.cmd(command)
        for switch in SWITCHES:
            tao.cmd(f"set bmad_com {switch} = F")
        tao.cmd(f"set bmad_com sr_wakes_on = {'T' if args.wake == 'on' else 'F'}")
        tao.track_beam(use_progress_bar=False)
        actual_input, _, actual_energy, _ = read_bmad(tao, start, beam)
        np.testing.assert_allclose(actual_input, values, rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(actual_energy, energy, rtol=1e-12)
        result, _, result_energy, _ = read_bmad(tao, name, beam)
        np.savez_compressed(
            output / f"{name}-{args.wake}.npz",
            input=actual_input, input_energy=actual_energy, result=result,
            energy=result_energy, charges=charges,
        )
        return 0

    output.mkdir(parents=True, exist_ok=False)
    selected_cases = args.case or DEFAULT_CASES
    if len(set(selected_cases)) != len(selected_cases):
        parser.error("Duplicate replay case")
    for name in selected_cases:
        for wake in ("off", "on"):
            subprocess.run([
                sys.executable, "-m", "archive.validate_end_wake_replays", "--lcls-root", str(root),
                "--bmad-prefix", str(args.bmad_prefix.resolve()), "--candidate", str(model_path.parent),
                "--run", str(args.run.resolve()), "--output", str(output),
                "--worker", name, "--wake", wake,
            ], check=True)
    model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    mass = cheetah.Species("electron", dtype=torch.float64).mass_eV.item()
    cases = {}
    arrays = {}
    for name in selected_cases:
        start, bins = CASES[name]
        before, after = point_index(report, start), point_index(report, name)
        saved = data["bmad_wake"][before]
        energy = float(data["bmad_energy_wake"][before])
        charges = data["charges"]
        beam = cheetah.ParticleBeam(
            torch.from_numpy(np.column_stack((saved, np.ones(len(saved))))),
            torch.tensor(energy, dtype=torch.float64), torch.from_numpy(charges.copy()),
            dtype=torch.float64,
        )
        elements = [element for element in model.elements if element.name.upper() == name]
        if len(elements) != 1 or not isinstance(elements[0], (cheetah.Cavity, cheetah.LongitudinalWake)):
            raise ValueError(f"Expected exactly one wake element for {name}")
        element = elements[0]
        configured_convention = element.wake_convention
        off = np.load(output / f"{name}-off.npz", allow_pickle=False)
        on = np.load(output / f"{name}-on.npz", allow_pickle=False)
        np.testing.assert_array_equal(off["charges"], on["charges"])
        np.testing.assert_allclose(off["input"], on["input"], rtol=0, atol=0)
        b_off = physical(off["result"], float(off["energy"]), mass)
        b_on = physical(on["result"], float(on["energy"]), mass)
        b_signal = b_on - b_off
        signal_rms = float(np.sqrt(np.mean(b_signal[:, 5] ** 2)))
        if not np.isfinite(signal_rms) or signal_rms <= 1e-3:
            raise ValueError(f"No nonzero Bmad wake response for {name}")
        element.wake = False
        with torch.no_grad():
            c_off_beam = element.track(beam)
        c_off = physical(c_off_beam.particles[:, :6].numpy(), c_off_beam.energy.item(), mass)
        element.wake = True
        configurations = {}
        conventions = (
            ("bmad", "bmad_20260508", "bmad_20260508_post_midpoint")
            if isinstance(element, cheetah.Cavity) else (configured_convention,)
        )
        if configured_convention not in conventions:
            raise ValueError(f"Unsupported candidate wake convention for {name}: {configured_convention}")
        for convention in conventions:
            element.wake_convention = convention
            for count in bins:
                element.wake_num_bins = count
                with torch.no_grad():
                    c_on_beam = element.track(beam)
                c_on = physical(c_on_beam.particles[:, :6].numpy(), c_on_beam.energy.item(), mass)
                key = f"{convention}-{count}"
                arrays[f"{name}-{key}-on"] = c_on
                configurations[key] = {
                    "total": metrics(c_on, b_on),
                    "induced_signal": metrics(c_on - c_off, b_signal),
                }
                c_signal_energy = (c_on - c_off)[:, 5]
                denominator = float(c_signal_energy @ c_signal_energy)
                if denominator <= 0:
                    raise ValueError(f"No nonzero Cheetah wake response for {name}: {key}")
                ratio = float(b_signal[:, 5] @ c_signal_energy / denominator)
                configurations[key]["bmad_over_cheetah_energy_signal_fit"] = ratio
                configurations[key]["energy_signal_fit_residual_rms_eV"] = float(
                    np.sqrt(np.mean((b_signal[:, 5] - ratio * c_signal_energy) ** 2))
                )
        refinement = {}
        for convention in conventions:
            for coarse, fine in zip(bins, bins[1:]):
                refinement[f"{convention}-{coarse}-{fine}"] = metrics(
                    arrays[f"{name}-{convention}-{fine}-on"],
                    arrays[f"{name}-{convention}-{coarse}-on"],
                )
        full = physical(data["bmad_wake"][after], data["bmad_energy_wake"][after], mass)
        full_input_bmad = physical(saved, energy, mass)
        full_input_cheetah = physical(
            data["cheetah_wake"][before], data["cheetah_energy_wake"][before], mass
        )
        cases[name] = {
            "start": start,
            "end": name,
            "s_m": report["cases"]["wake"]["per_exit"][after]["s_m"],
            "restart_off_transport": metrics(c_off, b_off),
            "restart_on_minus_full_bmad": metrics(b_on, full),
            "bmad_wake_signal_rms_eV": signal_rms,
            "configured_wake_convention": configured_convention,
            "full_run_entrance_cheetah_minus_bmad": metrics(full_input_cheetah, full_input_bmad),
            "cheetah_grid_refinement": refinement,
            "configurations": configurations,
        }
        if isinstance(element, cheetah.LongitudinalWake):
            full_cheetah = physical(
                data["cheetah_wake"][after], data["cheetah_energy_wake"][after], mass
            )
            cases[name]["full_run_wake_signal_residual"] = metrics(
                full_cheetah - full_input_cheetah, full - full_input_bmad
            )
        arrays[f"{name}-bmad-off"] = b_off
        arrays[f"{name}-bmad-on"] = b_on
        arrays[f"{name}-cheetah-off"] = c_off
    np.savez_compressed(output / "particles.npz", **arrays)
    result = {
        "status": "identical-input wake replays, not full-line or CSR-history validation",
        "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
        "rms_limits": LIMITS.tolist(),
        "max_limits": (5 * LIMITS).tolist(),
        "input_scope": "Bmad wake-only full-line entrance coordinates; restart recreates hidden particle state",
        "cases": cases,
        "candidate_sha256": sha256(model_path),
        "full_run_report_sha256": sha256(args.run / "report.json"),
        "full_run_particles_sha256": sha256(args.run / "particles.npz"),
        "script_sha256": sha256(Path(__file__)),
        "bmad_package_shared_library_sha256": library_hashes,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if all(
        case["restart_off_transport"]["passed"] and all(
            item["induced_signal"]["passed"]
            for key, item in case["configurations"].items()
            if key.rsplit("-", 1)[0] == case["configured_wake_convention"]
        )
        for case in cases.values()
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
