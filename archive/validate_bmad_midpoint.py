"""Probe a Bmad cavity midpoint with a marker and test whether splitting changes tracking."""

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
from archive.validate_end_wake_replays import CASES, metrics
from validate_injector import SWITCHES, sha256, source_hashes, verify_bmad_libraries
from validate_l0a import read_bmad
from validate_lcls import physical


def signal_metrics(on, off):
    result = metrics(on, off)
    del result["passed"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--rf-scan", type=Path, required=True)
    parser.add_argument("--cavity", choices=("K21_3D", "K21_4B", "K22_1A"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=("off", "on"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.lcls_root.resolve()
    candidate = args.candidate.resolve()
    model_path = candidate / "cathode_end_candidate.json"
    config = json.loads((candidate / "conversion.json").read_text())
    if config["scope"] != ["CATHODE", "END"] or sha256(model_path) != config["provenance"]["model_sha256"]:
        raise ValueError("Invalid candidate model")
    if source_hashes(root / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]:
        raise ValueError("LCLS source differs from conversion")
    if source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source differs from conversion")
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if package["version"] != config["provenance"]["bmad_version"] or library_hashes != config["provenance"]["bmad_package_shared_library_sha256"]:
        raise ValueError("Bmad package differs from conversion")
    scan_report = json.loads((args.rf_scan / "report.json").read_text())
    if scan_report["cavity"] != args.cavity or scan_report["candidate_sha256"] != sha256(model_path) or scan_report["input_sha256"] != sha256(args.input) or 1000 not in scan_report["rf_steps"]:
        raise ValueError("RF scan does not match this cavity, model, input and 1000-step grid")
    os.environ["LCLS_LATTICE"] = str(root)
    torch.set_num_threads(1)
    with np.load(args.input, allow_pickle=False) as data:
        particles = np.column_stack((data["input"], np.ones(len(data["input"]))))
        charges, energy = data["charges"], float(data["input_energy"])
    if particles.shape != (len(charges), 7) or not np.isfinite(particles).all() or not np.isfinite(charges).all() or np.any(charges <= 0):
        raise ValueError("Invalid replay input")
    beam = cheetah.ParticleBeam(
        torch.from_numpy(particles), torch.tensor(energy, dtype=torch.float64),
        torch.from_numpy(charges.copy()), dtype=torch.float64,
    )
    mass = beam.species.mass_eV.item()
    output = args.output.resolve()
    wrapper = output / "midpoint.lat.bmad"
    if args.worker:
        from pytao import Tao

        coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
        input_path = output / f"input-{args.worker}.bmad"
        np.savetxt(
            input_path, coords.numpy(), fmt="%.17g",
            header=f"species = electron\np0c = {p0c.item():.17g}\nstate = alive\ncharge_tot = {charges.sum():.17g}\n! x px y py z pz",
            comments="#",
        )
        tao = Tao(
            init_file=str(root / "bmad/models/cu_hxr/tao.init"), lattice_file=wrapper.name,
            noplot=True, so_lib=str(library),
        )
        if str(library) not in Path("/proc/self/maps").read_text():
            raise RuntimeError("The requested Tao library is not mapped")
        tao.cmd(f"set ele {args.cavity} n_rf_steps = 1000")
        if tao.ele_gen_attribs(args.cavity)["N_RF_STEPS"] != 1000:
            raise ValueError("Bmad RF-step setting did not take effect")
        names = tao.lat_list("CATHODE:END", "ele.name")
        pieces = [name for name in names if name.startswith(args.cavity + "#")]
        if len(pieces) < 2:
            raise ValueError(f"Marker did not split the cavity as expected: {pieces}")
        exit_name = pieces[-1]
        start = CASES[args.cavity][0]
        for command in (
            "set global lattice_calc_on = F",
            f"set beam_init position_file = {input_path}",
            f"set beam_init n_particle = {beam.num_particles}",
            "set beam_init n_bunch = 1",
            f"set beam_init track_start = {start}",
            f"set beam_init track_end = {exit_name}",
            "set beam saved_at = *",
            "set beam always_reinit = F",
        ):
            tao.cmd(command)
        for switch in SWITCHES:
            tao.cmd(f"set bmad_com {switch} = F")
        tao.cmd(f"set bmad_com sr_wakes_on = {'T' if args.worker == 'on' else 'F'}")
        tao.track_beam(use_progress_bar=False)
        actual_input, _, actual_energy, _ = read_bmad(tao, start, beam)
        np.testing.assert_allclose(actual_input, particles[:, :6], rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(actual_energy, energy, rtol=1e-12)
        mid, mid_bmad, mid_energy, mid_p0c = read_bmad(tao, "MIDSPLIT", beam)
        end, _, end_energy, _ = read_bmad(tao, exit_name, beam)
        head = tao.ele_head("MIDSPLIT")
        attributes = tao.ele_gen_attribs("MIDSPLIT")
        np.savez_compressed(
            output / f"split-{args.worker}.npz",
            midpoint=physical(mid, mid_energy, mass), midpoint_bmad=mid_bmad,
            midpoint_p0c=mid_p0c, midpoint_s=head["s"],
            marker_p0c=attributes["P0C"], marker_energy=attributes["E_TOT"],
            exit=physical(end, end_energy, mass),
        )
        return 0
    model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    matches = [element for element in model.elements if element.name.upper() == args.cavity]
    if len(matches) != 1 or not isinstance(matches[0], cheetah.Cavity):
        raise ValueError(f"Expected one {args.cavity} cavity")
    cavity = matches[0]
    output.mkdir(parents=True, exist_ok=False)
    wrapper.write_text(
        f"call, file = {root / 'bmad/models/cu_hxr/cu_hxr.lat.bmad'}\n"
        f"MIDSPLIT: marker, superimpose, ref = {args.cavity}, "
        f"ref_origin = beginning, offset = {cavity.length.item() / 2:.17g}\n"
    )
    for wake in ("off", "on"):
        subprocess.run([
            sys.executable, "-m", "archive.validate_bmad_midpoint", "--lcls-root", str(root),
            "--bmad-prefix", str(args.bmad_prefix.resolve()), "--candidate", str(candidate),
            "--input", str(args.input.resolve()), "--rf-scan", str(args.rf_scan.resolve()),
            "--cavity", args.cavity, "--output", str(output), "--worker", wake,
        ], check=True, cwd=output)
    cases = {}
    with np.load(output / "split-off.npz") as off, np.load(output / "split-on.npz") as on:
        for wake, split in (("off", off), ("on", on)):
            with np.load(args.rf_scan / f"bmad-1000-{wake}.npz") as baseline:
                cases[wake] = {
                    "split_minus_unsplit_exit": metrics(split["exit"], baseline["result"]),
                    "midpoint_s_m": float(split["midpoint_s"]),
                    "midpoint_bunch_p0c_eV": float(split["midpoint_p0c"]),
                    "midpoint_marker_p0c_eV": float(split["marker_p0c"]),
                    "midpoint_marker_energy_eV": float(split["marker_energy"]),
                }
        cases["midpoint_on_minus_off"] = signal_metrics(on["midpoint"], off["midpoint"])
    preserved = all(cases[wake]["split_minus_unsplit_exit"]["passed"] for wake in ("off", "on"))
    result = {
        "status": (
            "marker-split probe; midpoint is directly measured in the modified lattice, "
            "not necessarily the wake-kick state of the unsplit cavity"
        ),
        "cavity": args.cavity,
        "rf_steps": 1000,
        "split_preserves_unsplit_exit_within_comparison_budgets": preserved,
        "cases": cases,
        "candidate_sha256": sha256(model_path),
        "input_sha256": sha256(args.input),
        "rf_scan_report_sha256": sha256(args.rf_scan / "report.json"),
        "wrapper_sha256": sha256(wrapper),
        "script_sha256": sha256(Path(__file__)),
        "bmad_package_shared_library_sha256": library_hashes,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if preserved else 1


if __name__ == "__main__":
    raise SystemExit(main())
