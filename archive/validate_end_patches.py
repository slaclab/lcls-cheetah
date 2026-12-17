"""Compare the two END-line coordinate-rotation patches with Bmad."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import cheetah
from cheetah.utils.bmadx import cheetah_to_bmad_coords
from validate_injector import SWITCHES, sha256, source_hashes, verify_bmad_libraries
from validate_l0a import read_bmad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.lcls_root.resolve()
    candidate = args.candidate.resolve()
    output = args.output.resolve()
    config = json.loads((candidate / "conversion.json").read_text())
    model_path = candidate / "cathode_end_candidate.json"
    if config["scope"] != ["CATHODE", "END"] or sha256(model_path) != config["provenance"]["model_sha256"]:
        raise ValueError("Invalid END candidate or model hash")
    if source_hashes(root / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]:
        raise ValueError("LCLS source differs from conversion")
    if source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source differs from conversion")
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if package["version"] != config["provenance"]["bmad_version"] or library_hashes != config["provenance"]["bmad_package_shared_library_sha256"]:
        raise ValueError("Bmad package differs from conversion")
    os.environ["LCLS_LATTICE"] = str(root)
    torch.set_num_threads(1)
    from pytao import Tao

    tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
    model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    data = np.load(args.input, allow_pickle=False)
    particles, charges = data["input"], data["charge"]
    output.mkdir(parents=True, exist_ok=False)
    values = {}
    cases = {}
    limits = np.array([1e-12, 1e-13, 1e-12, 1e-13, 1e-12, 1e-13])
    for name in ("RODMP1H", "RODMP2H"):
        head = tao.ele_head(name)
        index = head["ix_ele"]
        before = tao.ele_head(str(index - 1))
        energy = tao.ele_gen_attribs(str(index - 1))["E_TOT"]
        beam = cheetah.ParticleBeam(
            torch.from_numpy(particles.copy()), torch.tensor(energy, dtype=torch.float64),
            torch.from_numpy(charges.copy()),
        )
        coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
        input_path = output / f"{name}-input.bmad"
        np.savetxt(
            input_path, coords.numpy(), fmt="%.17g",
            header=f"species = electron\np0c = {p0c.item():.17g}\nstate = alive\ncharge_tot = {charges.sum():.17g}\n! x px y py z pz",
            comments="#",
        )
        for command in (
            "set global lattice_calc_on = F",
            f"set beam_init position_file = {input_path}",
            f"set beam_init n_particle = {beam.num_particles}",
            "set beam_init n_bunch = 1",
            f"set beam_init track_start = {before['name']}",
            f"set beam_init track_end = {name}",
            "set beam saved_at = *",
            "set beam always_reinit = F",
        ):
            tao.cmd(command)
        for switch in SWITCHES:
            tao.cmd(f"set bmad_com {switch} = F")
        tao.track_beam(use_progress_bar=False)
        actual_input, _, _, _ = read_bmad(tao, str(index - 1), beam)
        np.testing.assert_allclose(actual_input, particles[:, :6], rtol=1e-10, atol=1e-13)
        bmad, _, _, _ = read_bmad(tao, str(index), beam)
        patches = [element for element in model.elements if element.name == name.lower()]
        if len(patches) != 1 or not isinstance(patches[0], cheetah.Patch):
            raise ValueError(f"Expected one patch for {name}")
        tracked = patches[0].track(beam).particles[:, :6].numpy()
        error = tracked - bmad
        rms = np.sqrt(np.mean(error**2, axis=0))
        maximum = np.max(np.abs(error), axis=0)
        values[f"{name}_bmad"] = bmad
        values[f"{name}_cheetah"] = tracked
        cases[name] = {
            "index": index,
            "s_m": head["s"],
            "rms": rms.tolist(),
            "maximum": maximum.tolist(),
            "passed": bool(np.isfinite(error).all() and np.all(rms <= limits) and np.all(maximum <= 5 * limits)),
        }
    np.savez_compressed(output / "particles.npz", **values)
    report = {
        "status": "isolated patch comparison; not a full-line validation",
        "passed": all(case["passed"] for case in cases.values()),
        "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "dimensionless"],
        "rms_limits": limits.tolist(),
        "max_limits": (5 * limits).tolist(),
        "cases": cases,
        "input_sha256": sha256(args.input),
        "candidate_sha256": sha256(model_path),
        "runner_sha256": sha256(Path(__file__)),
        "bmad_package_shared_library_sha256": library_hashes,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
