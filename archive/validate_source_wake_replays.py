"""Validate source-derived cavity normalization against saved direct Bmad traces."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import cheetah
from convert_lcls import source_wake_reference
from archive.validate_cavity_wake_trace import CASES, MOMENTUM_REFERENCE_EV, reproduction
from archive.validate_end_wake_replays import metrics
from validate_injector import sha256, source_hashes, verify_bmad_libraries
from validate_lcls import physical
from archive.validate_wake_bc2 import verify_source_references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--trace-run", type=Path, required=True)
    parser.add_argument("--placement-run", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="saved full-line Bmad run for upstream slave controls")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_path = args.candidate / "cathode_end_candidate.json"
    original_path = args.original / "cathode_end_candidate.json"
    config = json.loads((args.candidate / "conversion.json").read_text())
    trace = json.loads((args.trace_run / "report.json").read_text())
    placement = json.loads((args.placement_run / "report.json").read_text())
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    root = args.lcls_root.resolve()
    if (
        not trace["passed"] or not placement["passed"]
        or trace["provenance"]["candidate_sha256"] != sha256(original_path)
        or sha256(model_path) != config["provenance"]["model_sha256"]
        or library_hashes != trace["provenance"]["bmad_package_shared_library_sha256"]
        or library_hashes != config["provenance"]["bmad_package_shared_library_sha256"]
        or placement["trace_report_sha256"] != sha256(args.trace_run / "report.json")
        or source_hashes(root / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]
        or source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]
        or config["wake_convention_overrides"]
    ):
        raise ValueError("Candidate, inputs or packaged Bmad differ from the controlled references")
    verify_source_references(
        json.loads(original_path.read_text()), json.loads(model_path.read_text()),
        config["wake_source_references"],
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    mass = cheetah.Species("electron", dtype=torch.float64).mass_eV.item()
    model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    cavities = {element.name.upper(): element for element in model.elements if isinstance(element, cheetah.Cavity)}
    report = {
        "status": "local identical-input wake replays; not full-line agreement or CSR convergence",
        "dtype": "torch.float64", "device": "cpu",
        "python": os.sys.version, "torch": torch.__version__, "numpy": np.__version__,
        "reference_momentum_budget_eV": MOMENTUM_REFERENCE_EV,
        "energy_rms_budget_eV": 10.0, "energy_max_budget_eV": 50.0,
        "candidate_sha256": sha256(model_path), "conversion_sha256": sha256(args.candidate / "conversion.json"),
        "trace_report_sha256": sha256(args.trace_run / "report.json"),
        "placement_report_sha256": sha256(args.placement_run / "report.json"),
        "bmad_version": package["version"], "bmad_build": package["build"],
        "tao_library": str(library), "bmad_package_shared_library_sha256": library_hashes,
        "cheetah_path": str(Path(cheetah.__file__).resolve()),
        "cheetah_python_source_sha256": config["provenance"]["cheetah_python_source_sha256"],
        "runner_sha256": sha256(Path(__file__)), "cases": {}, "placement_cases": {}, "slave_cases": {},
    }

    def replay(name, steps, saved_directory, reference, source_reference, local_p0c, input_path=None):
        if input_path is None:
            input_path = args.runs / CASES[name][1] / f"{name}-off.npz"
        if name in trace["cases"] and sha256(input_path) != trace["cases"][name]["input_sha256"]:
            raise ValueError(f"Changed replay input for {name}")
        with np.load(input_path, allow_pickle=False) as saved:
            beam = cheetah.ParticleBeam(
                particles=torch.from_numpy(np.column_stack((saved["input"], np.ones(len(saved["input"]))))),
                energy=torch.tensor(float(saved["input_energy"]), dtype=torch.float64),
                particle_charges=torch.from_numpy(saved["charges"].copy()), dtype=torch.float64,
            )
        cavity = cavities[name].clone()
        cavity.num_steps = steps
        cavity.wake_reference_position = torch.tensor(source_reference["reference_position_m"], dtype=torch.float64)
        if source_reference["slice_reference_position_m"] != reference["rf_s_rel"]:
            raise ValueError(f"Source position disagrees with direct trace for {name}")
        results = {}
        for wake in ("off", "on"):
            cavity.wake = wake == "on"
            with torch.no_grad():
                tracked = cavity.track(beam)
            torch.testing.assert_close(tracked.particle_charges, beam.particle_charges, rtol=0, atol=0)
            torch.testing.assert_close(tracked.survival_probabilities, beam.survival_probabilities, rtol=0, atol=0)
            results[wake] = physical(
                tracked.particles[:, :6].numpy(), tracked.energy.item(), beam.species.mass_eV.item(),
            )
        gain = -cavity.voltage * cavity.phase.deg2rad().cos() * beam.species.num_elementary_charges
        energy = beam.energy + gain * cavity._bmad_wake_reference_fraction()
        predicted_p0c = float((energy.square() - beam.species.mass_eV.square()).sqrt())
        error = predicted_p0c - local_p0c
        with np.load(saved_directory / f"bmad-{steps}-off.npz") as off, np.load(
            saved_directory / f"bmad-{steps}-on.npz",
        ) as on:
            checks = {
                "off_transport": reproduction(results["off"], off["result"]),
                "total": metrics(results["on"], on["result"]),
                "induced_signal": metrics(results["on"] - results["off"], on["result"] - off["result"]),
                "reference_momentum_error_eV": error,
                "source_reference": source_reference, "wake_bins": cavity.wake_num_bins,
            }
        checks["passed"] = bool(
            abs(error) <= MOMENTUM_REFERENCE_EV
            and all(checks[key]["passed"] for key in ("off_transport", "total", "induced_signal"))
        )
        np.savez_compressed(output / f"{name}-{steps}-{saved_directory.parent.name}.npz", **results)
        return checks

    for name, saved in trace["cases"].items():
        report["cases"][name] = {
            steps: replay(
                name, int(steps), args.trace_run / name, row["reference"],
                config["wake_source_references"][name], row["local_p0c_eV"],
            )
            for steps, row in saved["rf_steps"].items()
        }
    from pytao import Tao

    os.environ["LCLS_LATTICE"] = str(root)
    tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
    if str(library) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("The requested Tao library is not mapped")
    original_length = tao.ele_gen_attribs("DL00")["L"]
    shift = placement["upstream_DL00_length_shift_m"]
    tao.cmd(f"set ele DL00 l = {original_length + shift:.17g}")
    np.testing.assert_allclose(tao.ele_gen_attribs("DL00")["L"], original_length + shift, rtol=0, atol=1e-14)
    for name, saved in placement["cases"].items():
        source_reference = source_wake_reference(tao, name, [tao.ele_head(name)])
        report["placement_cases"][name] = replay(
            name, 1000, args.placement_run / name, saved["shifted_reference"], source_reference,
            saved["shifted_local_p0c_eV"],
        )
    full_report = json.loads((args.run / "report.json").read_text())
    if full_report["provenance"]["candidate_sha256"] != sha256(original_path):
        raise ValueError("Upstream launch particles do not belong to the original comparison")
    report["upstream_source_report_sha256"] = sha256(args.run / "report.json")
    report["upstream_source_particles_sha256"] = sha256(args.run / "particles.npz")
    worker = Path(__file__).with_name("validate_k21_wake_rf_steps.py")
    report["rf_worker_sha256"] = sha256(worker)
    starts = {"K21_1B": "ZLIN01", "K21_1C": "DAQA2"}
    upstream = output / "upstream"
    upstream.mkdir()
    with np.load(args.run / "particles.npz", allow_pickle=False) as full:
        for name, start in starts.items():
            directory = upstream / name
            directory.mkdir()
            indices = [i for i, point in enumerate(full_report["cases"]["wake"]["per_exit"]) if point["name"] == start]
            if len(indices) != 1:
                raise ValueError(f"Missing unique launch point {start}")
            index = indices[0]
            np.savez_compressed(
                directory / "input.npz", input=full["bmad_wake"][index],
                charges=full["charges"], input_energy=full["bmad_energy_wake"][index],
            )

    def track_upstream(name, wake):
        directory = upstream / name
        command = [
            sys.executable, "-m", "archive.validate_k21_wake_rf_steps", "--lcls-root", str(root),
            "--bmad-prefix", str(args.bmad_prefix.resolve()), "--candidate", str(args.candidate.resolve()),
            "--input", str(directory / "input.npz"), "--output", str(directory), "--cavity", name,
            "--worker", "1000", "--wake", wake, "--trace-mode", "active",
            "--trace-library", str((args.trace_run / "libcavity_wake_trace.so").resolve()),
        ]
        subprocess.run(command, check=True)
        return command

    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = [executor.submit(track_upstream, name, wake) for name in starts for wake in ("off", "on")]
        report["upstream_commands"] = [job.result() for job in jobs]
    with np.load(args.run / "particles.npz", allow_pickle=False) as full:
        for name in starts:
            directory = upstream / name
            with (directory / "trace-1000-on-reference.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != 1 or rows[0]["owner"] != name:
                raise ValueError(f"Unexpected source wake owner: {rows}")
            with (directory / "trace-1000-on-particles.csv").open() as stream:
                particles = [row for row in csv.DictReader(stream) if row["event"] == "before"]
            local = np.array([float(row["p0c"]) for row in particles])
            if len(local) == 0 or not np.all(local == local[0]):
                raise ValueError("Invalid local reference in upstream trace")
            check = replay(
                name, 1000, directory, {"rf_s_rel": float(rows[0]["rf_s_rel"])},
                config["wake_source_references"][name], float(local[0]), directory / "input.npz",
            )
            points = full_report["cases"]["wake"]["per_exit"]
            exit_name = config["wake_source_references"][name]["piece"]
            indices = [i for i, point in enumerate(points) if point["name"] == exit_name]
            if len(indices) != 1:
                raise ValueError(f"Missing saved exit {exit_name}")
            index = indices[0]
            with np.load(directory / "bmad-1000-on.npz") as on:
                expected = physical(full["bmad_wake"][index], full["bmad_energy_wake"][index], mass)
                check["bmad_restart_reproduction"] = metrics(on["result"], expected)
            check["passed"] = check["passed"] and check["bmad_restart_reproduction"]["passed"]
            report["slave_cases"][name] = check
    report["passed"] = all(
        row["passed"] for rows in report["cases"].values() for row in rows.values()
    ) and all(row["passed"] for row in report["placement_cases"].values()) and all(
        row["passed"] for row in report["slave_cases"].values()
    )
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "passed": report["passed"],
        "max_signal_rms_eV": max(row["induced_signal"]["rms"][5] for rows in report["cases"].values() for row in rows.values()),
        "placement_signal_rms_eV": {name: row["induced_signal"]["rms"][5] for name, row in report["placement_cases"].items()},
        "slave_signal_rms_eV": {name: row["induced_signal"]["rms"][5] for name, row in report["slave_cases"].items()},
    }, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
