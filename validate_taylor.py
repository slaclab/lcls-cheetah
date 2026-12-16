"""Verify the two source LH_UND Taylor maps as Cheetah transfer maps."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import cheetah
from cheetah.latticejson import save_cheetah_model
from cheetah.utils.bmadx import cheetah_to_bmad_coords
from validate_injector import SWITCHES, sha256, source_hashes, verify_bmad_libraries
from validate_l0a import read_bmad

LIMITS = np.array([1e-11, 1e-12, 1e-11, 1e-12, 1e-11, 1e-6])


def convert_map(tao, index, name):
    head = tao.ele_head(str(index))
    attrs = tao.ele_gen_attribs(str(index))
    polynomial = tao.ele_taylor(str(index))
    if head["key"] != "Taylor":
        raise ValueError(f"{index} is not a Taylor element")
    if any(attrs.get(key, 0) != 0 for key in ("X_OFFSET", "Y_OFFSET", "Z_OFFSET", "X_PITCH", "Y_PITCH", "TILT")):
        raise ValueError(f"Offsets in Taylor element {index} are not supported")
    matrix = torch.eye(7, dtype=torch.float64)
    matrix[:6] = 0
    for output in polynomial["data"]:
        if output["ref"] != 0:
            raise ValueError("Nonzero Taylor reference coordinates are unsupported")
        for term in output["data"]:
            powers = [term[f"exp{i}"] for i in range(1, 7)]
            if sum(powers) != 1 or powers.count(1) != 1:
                raise ValueError("Only first-order source Taylor maps are supported")
            matrix[output["index"] - 1, powers.index(1)] += term["coef"]
    identity = torch.eye(6, dtype=torch.float64)
    if not (torch.equal(matrix[4:6, :6], identity[4:6]) and torch.equal(matrix[:4, 4:6], identity[:4, 4:6])):
        raise ValueError("Source Taylor map requires longitudinal coordinate conversion")
    return cheetah.CustomTransferMap(
        matrix,
        length=torch.tensor(attrs["L"], dtype=torch.float64),
        name=name,
        dtype=torch.float64,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.lcls_root.resolve()
    os.environ["LCLS_LATTICE"] = str(root)
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    torch.set_num_threads(1)
    from pytao import Tao

    tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
    if str(library) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("The requested Tao library is not mapped")
    indices = [int(i) for i in tao.lat_list("CATHODE:TD11", "ele.ix_ele")]
    heads = [tao.ele_head(str(i)) for i in indices]
    matches = [h for h in heads if h["name"] == "LH_UND" and h["key"] == "Taylor"]
    if len(matches) != 2:
        raise ValueError("Expected exactly two LH_UND source Taylor maps")
    first, second = [h["ix_ele"] for h in matches]
    entry = first - 1
    between = tao.ele_head(str(first + 1))
    if second != first + 2 or between["name"] != "HTRUND" or between["s"] != matches[0]["s"]:
        raise ValueError("Unexpected boundaries between LH_UND maps")
    first_map = convert_map(tao, first, "lh_und_1")
    second_map = convert_map(tao, second, "lh_und_2")
    model = cheetah.Segment([first_map, cheetah.Marker(name="htrund"), second_map], name="lh_und_pair")
    input_data = np.load(args.input, allow_pickle=False)
    particles = input_data["input"]
    charges = input_data["charge"]
    if particles.ndim != 2 or particles.shape[1] != 7 or charges.shape != (len(particles),):
        raise ValueError("Unexpected input particle shape")
    energy = tao.ele_gen_attribs(str(entry))["E_TOT"]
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
    for command in (
        "set global lattice_calc_on = F",
        f"set beam_init position_file = {input_path}",
        f"set beam_init n_particle = {beam.num_particles}",
        "set beam_init n_bunch = 1",
        f"set beam_init track_start = {entry}",
        f"set beam_init track_end = {second}",
        "set beam saved_at = *",
        "set beam always_reinit = F",
    ):
        tao.cmd(command)
    for switch in SWITCHES:
        tao.cmd(f"set bmad_com {switch} = F")
    tao.cmd(
        "set global track_type = beam; set global lattice_calc_on = T; "
        "set global lattice_calc_on = F; set global track_type = single"
    )
    expected_input, _, _, _ = read_bmad(tao, str(entry), beam)
    np.testing.assert_allclose(expected_input, particles[:, :6], rtol=1e-10, atol=1e-13)
    output_model = output / "lh_und_maps.json"
    save_cheetah_model(model, str(output_model), info="Two source LH_UND linear Taylor maps; isolated test only")
    restored = cheetah.Segment.from_lattice_json(str(output_model), dtype=torch.float64)
    with torch.no_grad():
        np.testing.assert_allclose(model(beam).particles.numpy(), restored(beam).particles.numpy(), rtol=1e-12, atol=1e-14)
    arrays = {"input": particles, "charges": charges}
    results = {}
    current = beam
    for name, element, index in (
        ("first", first_map, first),
        ("middle_marker", model.elements[1], first + 1),
        ("second", second_map, second),
    ):
        with torch.no_grad():
            current = element(current)
        expected, source_coords, source_energy, source_p0c = read_bmad(tao, str(index), beam)
        np.testing.assert_allclose(current.energy.item(), source_energy, rtol=1e-12)
        actual = current.particles[:, :6].numpy()
        difference = actual - expected
        difference[:, 5] *= source_p0c
        rms = np.sqrt(np.mean(difference**2, axis=0))
        maximum = np.max(np.abs(difference), axis=0)
        passed = bool(np.isfinite(difference).all() and np.all(rms <= LIMITS) and np.all(maximum <= 5 * LIMITS))
        results[name] = {
            "bmad_index": index,
            "source_name": tao.ele_head(str(index))["name"],
            "s_m": tao.ele_head(str(index))["s"],
            "rms_error": rms.tolist(),
            "max_error": maximum.tolist(),
            "passed": passed,
        }
        arrays[f"cheetah_{name}"] = actual
        arrays[f"bmad_{name}"] = expected
        arrays[f"bmad_coordinates_{name}"] = source_coords
    drift_y = particles[:, 2] + first_map.length.item() * particles[:, 3]
    response = float(np.max(np.abs(arrays["bmad_first"][:, 2] - drift_y)))
    passed = all(point["passed"] for point in results.values()) and response > 1e-10
    np.savez_compressed(output / "particles.npz", **arrays)
    report = {
        "scope": [tao.ele_head(str(entry))["name"], "LH_UND", "HTRUND", "LH_UND"],
        "status": "isolated Taylor map transport; not full injector or collective tracking",
        "passed": passed,
        "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
        "rms_limits": LIMITS.tolist(),
        "max_limits": (5 * LIMITS).tolist(),
        "reference_energy_eV": energy,
        "response_relative_to_linear_drift_max_y_m": response,
        "source_matrices": [first_map.predefined_transfer_map.tolist(), second_map.predefined_transfer_map.tolist()],
        "results": results,
        "physics": "isolated linear source Taylor maps; collectives, radiation, aperture off",
        "provenance": {
            "bmad_version": package["version"],
            "bmad_build": package["build"],
            "tao_library": str(library),
            "bmad_package_shared_library_sha256": library_hashes,
            "cheetah_path": str(Path(cheetah.__file__).resolve()),
            "cheetah_python_source_sha256": source_hashes(Path(cheetah.__file__).parent, "*.py"),
            "lcls_bmad_source_sha256": source_hashes(root / "bmad", "*.bmad"),
            "input_sha256": sha256(args.input),
            "model_sha256": sha256(output_model),
            "runner_sha256": sha256(Path(__file__)),
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": passed, "response_y_m": response, "results": results}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
