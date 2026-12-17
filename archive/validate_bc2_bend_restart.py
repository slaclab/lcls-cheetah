"""Compare continuous and restarted Bmad tracking across the first BC2 bends."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import cheetah
from archive.bmad_issue_diagnostics import cached_beta, configure_beam, rms, snapshot, write_bunch
from cheetah.utils.bmadx import bmad_to_cheetah_coords
from validate_injector import sha256, source_hashes, verify_bmad_libraries


BENDS = {"BX22": ("D21OA", "BX22#2"), "BX23": ("DDGA", "BX23#2")}


def converted(snapshot_values, prefix, mass):
    coords = np.stack(
        [snapshot_values[f"{prefix}_{name}"] for name in ("x", "px", "y", "py", "z", "pz")],
        axis=-1,
    )
    p0c = snapshot_values[f"{prefix}_p0c"]
    np.testing.assert_array_equal(p0c, p0c[0])
    particles, energy = bmad_to_cheetah_coords(
        torch.from_numpy(coords), torch.tensor(p0c[0], dtype=torch.float64),
        torch.tensor(mass, dtype=torch.float64),
    )
    return particles[:, :6].numpy(), energy.item()


def worker(args, library):
    from pytao import Tao

    os.environ["LCLS_LATTICE"] = str(args.lcls_root)
    tao = Tao(init_file=str(args.lcls_root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
    if str(library) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("The requested Tao library is not mapped")
    model = cheetah.Segment.from_lattice_json(str(args.candidate / "cathode_end_candidate.json"), dtype=torch.float64)
    for element in model.elements:
        if isinstance(element, cheetah.Cavity):
            tao.cmd(f"set ele {element.name.upper()} n_rf_steps = {element.num_steps}")
            if tao.ele_gen_attribs(element.name.upper())["N_RF_STEPS"] != element.num_steps:
                raise ValueError(f"RF grid mismatch at {element.name}")
    mode, wake = args.worker.split(":")
    if mode == "full":
        start, end = "CATHODE", BENDS["BX23"][1]
        input_path = args.run / "input.bmad"
    else:
        start, end = BENDS[mode]
        input_path = args.output / f"{mode}-{wake}-input.bmad"
    configure_beam(tao, input_path, start, end)
    tao.cmd(f"set bmad_com sr_wakes_on = {'T' if wake == 'on' else 'F'}")
    tao.track_beam(use_progress_bar=False)
    values = {}
    bends = BENDS if mode == "full" else {mode: BENDS[mode]}
    for name, (entry, exit_) in bends.items():
        for label, point in (("start", entry), ("end", exit_)):
            data = snapshot(tao, point)
            values.update({f"{name}_{label}_{key}": value for key, value in data.items()})
            if label == "start":
                tao.cmd(f"write beam -hdf5 -at {point} {args.output / f'{mode}-{wake}-{name}.h5'}")
                if mode == "full":
                    write_bunch(args.output / f"{name}-{wake}-input.bmad", data)
        values[f"{name}_length_m"] = tao.ele_head(exit_)["s"] - tao.ele_head(entry)["s"]
    np.savez_compressed(args.output / f"{mode}-{wake}.npz", **values)
    print(f"{mode} wakes {wake}: completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("lcls_root", "bmad_prefix", "candidate", "run", "output"):
        setattr(args, name, getattr(args, name).resolve())
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if args.worker:
        worker(args, library)
        return
    config = json.loads((args.candidate / "conversion.json").read_text())
    report_path = args.run / "report.json"
    report = json.loads(report_path.read_text())
    model = args.candidate / "cathode_end_candidate.json"
    if report["scope"] != ["CATHODE", "END"] or config["scope"] != report["scope"]:
        raise ValueError("Expected an END model and completed END comparison")
    if sha256(model) != config["provenance"]["model_sha256"] or sha256(model) != report["provenance"]["candidate_sha256"]:
        raise ValueError("Candidate does not match the saved comparison")
    if source_hashes(args.lcls_root / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]:
        raise ValueError("LCLS source differs from conversion")
    if source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source differs from conversion")
    if package["version"] != config["provenance"]["bmad_version"] or library_hashes != config["provenance"]["bmad_package_shared_library_sha256"]:
        raise ValueError("Bmad package differs from conversion")
    args.output.mkdir(parents=True, exist_ok=False)
    base = [
        sys.executable, "-m", "archive.validate_bc2_bend_restart",
        "--lcls-root", str(args.lcls_root), "--bmad-prefix", str(args.bmad_prefix),
        "--candidate", str(args.candidate), "--run", str(args.run), "--output", str(args.output),
    ]
    for wake in ("off", "on"):
        for mode in ("full", *BENDS):
            subprocess.run([*base, "--worker", f"{mode}:{wake}"], check=True)
    mass = cheetah.Species("electron", dtype=torch.float64).mass_eV.item()
    result = {
        "status": "Bmad restart control; cached beta inferred from HDF5 time, not a physical correction",
        "particle_count": 128,
        "baseline_max_tau_m": 1e-12,
        "baseline_max_energy_eV": 1e-3,
        "controls": {},
        "candidate_sha256": sha256(model),
        "source_report_sha256": sha256(report_path),
        "source_particles_sha256": sha256(args.run / "particles.npz"),
        "source_bmad_input_sha256": sha256(args.run / "input.bmad"),
        "bmad_package_shared_library_sha256": library_hashes,
        "script_sha256": sha256(Path(__file__)),
    }
    all_baselines_pass = True
    with np.load(args.run / "particles.npz", allow_pickle=False) as saved:
        for wake, case in (("off", "off"), ("on", "wake")):
            points = report["cases"][case]["per_exit"]
            for name, (entry, exit_) in BENDS.items():
                with np.load(args.output / f"full-{wake}.npz") as full, np.load(args.output / f"{name}-{wake}.npz") as restart:
                    prefix = f"{name}_start"
                    end_prefix = f"{name}_end"
                    for field in ("x", "px", "y", "py", "z", "pz", "p0c", "charge"):
                        np.testing.assert_allclose(full[f"{prefix}_{field}"], restart[f"{prefix}_{field}"], rtol=1e-12, atol=1e-15)
                    beta_full = cached_beta(args.output / f"full-{wake}-{name}.h5", full[f"{prefix}_z"])
                    beta_restart = cached_beta(args.output / f"{name}-{wake}-{name}.h5", restart[f"{prefix}_z"])
                    p0c = full[f"{prefix}_p0c"][0]
                    beta_ref = p0c / np.hypot(p0c, mass)
                    length = float(full[f"{name}_length_m"])
                    predicted = length * (beta_full - beta_restart) / beta_ref
                    observed = full[f"{end_prefix}_z"] - restart[f"{end_prefix}_z"]
                    control = {
                        "entry": entry, "exit": exit_, "length_m": length,
                        "full_minus_restart_start_time_rms_s": rms(full[f"{prefix}_t"] - restart[f"{prefix}_t"]),
                        "full_minus_restart_z_rms_m": rms(observed),
                        "full_minus_restart_beta_rms": rms(beta_full - beta_restart),
                        "predicted_z_rms_m": rms(predicted),
                        "prediction_residual_rms_m": rms(observed - predicted),
                        "baseline": {},
                    }
                    for label, point in (("start", entry), ("end", exit_)):
                        indices = [i for i, p in enumerate(points) if p["name"] == point]
                        if len(indices) != 1:
                            raise ValueError(f"Missing or ambiguous source checkpoint: {point}")
                        i = indices[0]
                        full_coords, full_energy = converted(full, f"{name}_{label}", mass)
                        restart_coords, _ = converted(restart, f"{name}_{label}", mass)
                        saved_coords = saved[f"bmad_{case}"][i]
                        ref = saved[f"bmad_energy_{case}"][i]
                        full_pc = np.sqrt(full_energy**2 - mass**2)
                        saved_pc = np.sqrt(ref**2 - mass**2)
                        energy_delta = full_energy + full_coords[:, 5] * full_pc - ref - saved_coords[:, 5] * saved_pc
                        tau_delta = full_coords[:, 4] - saved_coords[:, 4]
                        baseline_passed = bool(np.max(np.abs(tau_delta)) <= 1e-12 and np.max(np.abs(energy_delta)) <= 1e-3)
                        all_baselines_pass &= baseline_passed
                        cheetah_tau = saved[f"cheetah_{case}"][i, :, 4]
                        control["baseline"][label] = {
                            "saved_bmad_max_tau_m": float(np.max(np.abs(tau_delta))),
                            "saved_bmad_max_energy_eV": float(np.max(np.abs(energy_delta))),
                            "passed": baseline_passed,
                            "cheetah_minus_full_tau_rms_m": rms(cheetah_tau - full_coords[:, 4]),
                            "cheetah_minus_restart_tau_rms_m": rms(cheetah_tau - restart_coords[:, 4]),
                        }
                    result["controls"][f"{name}_wake_{wake}"] = control
    result["baseline_passed"] = all_baselines_pass
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["controls"], indent=2))
    if not all_baselines_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
