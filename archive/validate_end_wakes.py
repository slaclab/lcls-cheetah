"""Compare the source resistive-wall wake markers in fresh Bmad processes."""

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

NAMES = ("RWWAKE3H", "RWWAKE4H", "RWWAKE5H")
LIMITS = np.array([1e-12, 1e-13, 1e-12, 1e-13, 1e-12, 20.0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=NAMES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.lcls_root.resolve()
    candidate = args.candidate.resolve()
    output = args.output.resolve()
    model_path = candidate / "cathode_end_candidate.json"
    config = json.loads((candidate / "conversion.json").read_text())
    if config["scope"] != ["CATHODE", "END"] or sha256(model_path) != config["provenance"]["model_sha256"]:
        raise ValueError("Invalid END candidate or model hash")
    if source_hashes(root / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]:
        raise ValueError("LCLS source differs from conversion")
    if source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source differs from conversion")
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if package["version"] != config["provenance"]["bmad_version"] or library_hashes != config["provenance"]["bmad_package_shared_library_sha256"]:
        raise ValueError("Bmad package differs from conversion")
    if not args.worker:
        output.mkdir(parents=True, exist_ok=False)
        for name in NAMES:
            subprocess.run([
                sys.executable, "-m", "archive.validate_end_wakes", "--lcls-root", str(root),
                "--bmad-prefix", str(args.bmad_prefix.resolve()), "--candidate", str(candidate),
                "--input", str(args.input.resolve()), "--output", str(output), "--worker", name,
            ], check=True)
        cases = {name: json.loads((output / f"{name}.json").read_text()) for name in NAMES}
        report = {
            "status": "isolated marker wake comparison; not a full-line validation",
            "passed": all(case["passed"] for case in cases.values()),
            "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
            "rms_limits": LIMITS.tolist(),
            "max_limits": (5 * LIMITS).tolist(),
            "cases": cases,
            "input_sha256": sha256(args.input),
            "candidate_sha256": sha256(model_path),
            "runner_sha256": sha256(Path(__file__)),
            "bmad_package_shared_library_sha256": library_hashes,
        }
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    os.environ["LCLS_LATTICE"] = str(root)
    torch.set_num_threads(1)
    from pytao import Tao

    tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
    head = tao.ele_head(args.worker)
    index = head["ix_ele"]
    before = tao.ele_head(str(index - 1))
    energy = tao.ele_gen_attribs(str(index - 1))["E_TOT"]
    data = np.load(args.input, allow_pickle=False)
    if (
        data["input"].ndim != 2 or data["input"].shape[1] != 7
        or data["charge"].shape != (len(data["input"]),)
        or not np.isfinite(data["input"]).all() or not np.isfinite(data["charge"]).all()
        or np.any(data["charge"] <= 0)
    ):
        raise ValueError("Invalid input particles or charge weights")
    beam = cheetah.ParticleBeam(
        torch.from_numpy(data["input"].copy()), torch.tensor(energy, dtype=torch.float64),
        torch.from_numpy(data["charge"].copy()),
    )
    coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
    input_path = output / f"{args.worker}-input.bmad"
    np.savetxt(
        input_path, coords.numpy(), fmt="%.17g",
        header=f"species = electron\np0c = {p0c.item():.17g}\nstate = alive\ncharge_tot = {beam.particle_charges.sum().item():.17g}\n! x px y py z pz",
        comments="#",
    )
    for command in (
        "set global lattice_calc_on = F",
        f"set beam_init position_file = {input_path}",
        f"set beam_init n_particle = {beam.num_particles}",
        "set beam_init n_bunch = 1",
        f"set beam_init track_start = {before['name']}",
        f"set beam_init track_end = {args.worker}",
        "set beam saved_at = *",
        "set beam always_reinit = F",
    ):
        tao.cmd(command)
    for switch in SWITCHES:
        tao.cmd(f"set bmad_com {switch} = F")
    tao.cmd("set bmad_com sr_wakes_on = T")
    tao.track_beam(use_progress_bar=False)
    actual_input, _, _, _ = read_bmad(tao, str(index - 1), beam)
    np.testing.assert_allclose(actual_input, beam.particles[:, :6].numpy(), rtol=1e-10, atol=1e-13)
    bmad, _, bmad_energy, _ = read_bmad(tao, str(index), beam)
    model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    wakes = [element for element in model.elements if element.name == args.worker.lower()]
    if len(wakes) != 1 or not isinstance(wakes[0], cheetah.LongitudinalWake) or not wakes[0].wake:
        raise ValueError(f"Expected one enabled wake for {args.worker}")
    tracked = wakes[0].track(beam)
    c_values = tracked.particles[:, :6].numpy()
    mass = beam.species.mass_eV.item()
    error = physical(c_values, tracked.energy.item(), mass) - physical(bmad, bmad_energy, mass)
    signal = physical(bmad, bmad_energy, mass) - physical(actual_input, energy, mass)
    rms = np.sqrt(np.mean(error**2, axis=0))
    maximum = np.max(np.abs(error), axis=0)
    signal_rms = float(np.sqrt(np.mean(signal[:, 5]**2)))
    np.savez_compressed(output / f"{args.worker}.npz", bmad=bmad, cheetah=c_values, input=actual_input)
    case = {
        "index": index,
        "s_m": head["s"],
        "rms": rms.tolist(),
        "maximum": maximum.tolist(),
        "bmad_energy_signal_rms_eV": signal_rms,
        "passed": bool(np.isfinite(error).all() and signal_rms > 1e-3 and np.all(rms <= LIMITS) and np.all(maximum <= 5 * LIMITS)),
    }
    (output / f"{args.worker}.json").write_text(json.dumps(case, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
