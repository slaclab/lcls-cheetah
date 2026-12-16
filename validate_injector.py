"""Compare the CATHODE-to-ZLIN00 pre-RF transport section with Tao."""

import argparse
import hashlib
import json
import os
import platform
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc

import cheetah
from cheetah.latticejson import save_cheetah_model
from cheetah.utils.bmadx import bmad_to_cheetah_coords, cheetah_to_bmad_coords

START = "CATHODE"
END = "ZLIN00"
FLOORS = np.array([1e-10, 1e-11, 1e-10, 1e-11, 1e-10, 1e-10])
SWITCHES = (
    "csr_and_space_charge_on",
    "sr_wakes_on",
    "lr_wakes_on",
    "radiation_damping_on",
    "radiation_fluctuations_on",
    "aperture_limit_on",
)
CASES = {
    "source": (0.0, 0.0, 0.0),
    "solenoid_positive": (3.0, 0.0, 0.0),
    "solenoid_negative": (-3.0, 0.0, 0.0),
    "normal_positive": (0.0, 0.3, 0.0),
    "normal_negative": (0.0, -0.3, 0.0),
    "skew_positive": (0.0, 0.0, 0.2),
    "skew_negative": (0.0, 0.0, -0.2),
    "combined": (3.0, 0.3, -0.2),
    "combined_reversed": (-3.0, -0.3, 0.2),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes(root, pattern):
    return {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob(pattern))
        if path.is_file()
    }


def verify_bmad_libraries(prefix):
    prefix = prefix.resolve()
    library = (prefix / "lib/libtao.so").resolve(strict=True)
    records = list((prefix / "conda-meta").glob("bmad-*.json"))
    if len(records) != 1:
        raise ValueError("Expected exactly one Bmad conda package record")
    record = json.loads(records[0].read_text())
    hashes = {}
    for entry in record["paths_data"]["paths"]:
        relative = entry["_path"]
        if relative.startswith("lib/") and ".so" in Path(relative).name:
            actual = sha256(prefix / relative)
            if actual != entry["sha256_in_prefix"]:
                raise ValueError(f"Modified Bmad package library: {relative}")
            hashes[relative] = actual
    if str(library.relative_to(prefix)) not in hashes:
        raise ValueError("Tao library is not part of the verified Bmad package")
    return library, record, hashes


def moments(particles, charge):
    weights = np.abs(charge)
    mean = np.average(particles, axis=0, weights=weights)
    centered = particles - mean
    covariance = (centered.T * weights) @ centered / weights.sum()
    twiss = {}
    for label, offset in (("x", 0), ("y", 2)):
        matrix = covariance[offset:offset + 2, offset:offset + 2]
        emittance = np.sqrt(np.linalg.det(matrix))
        if not np.isfinite(emittance) or emittance <= 0:
            raise ValueError(f"Invalid projected {label} emittance")
        twiss[label] = {
            "emittance": float(emittance),
            "beta": float(matrix[0, 0] / emittance),
            "alpha": float(-matrix[0, 1] / emittance),
            "gamma": float(matrix[1, 1] / emittance),
        }
    return {"mean": mean.tolist(), "covariance": covariance.tolist(), "twiss": twiss}


def plot_phase_space(path, bmad, cheetah_particles):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (x, y, xlabel, ylabel) in zip(axes, (
        (0, 1, "x [m]", "px / p0"),
        (2, 3, "y [m]", "py / p0"),
        (4, 5, "tau [m]", "delta"),
    )):
        ax.scatter(
            bmad[:, x], bmad[:, y], s=24, facecolors="none",
            edgecolors="tab:blue", linewidths=0.8, label="Bmad",
        )
        ax.scatter(
            cheetah_particles[:, x], cheetah_particles[:, y], s=16,
            marker="x", color="tab:orange", linewidths=0.8, label="Cheetah",
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.lcls_root.resolve()
    prefix = args.bmad_prefix.resolve()
    init = root / "bmad/models/cu_hxr/tao.init"
    lattice = root / "bmad/models/cu_hxr/cu_hxr.lat.bmad"
    library, record, library_hashes = verify_bmad_libraries(prefix)
    if not hasattr(cheetah.Segment, "beam_along_segment_with_csr"):
        raise RuntimeError("The FACET-II Cheetah fork is required; see README")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["LCLS_LATTICE"] = str(root)
    torch.set_num_threads(1)

    from pytao import Tao

    tao = Tao(init_file=str(init), noplot=True, so_lib=str(library))
    mapped = Path("/proc/self/maps").read_text()
    if str(library) not in mapped:
        raise RuntimeError(f"Requested Tao library is not mapped: {library}")
    initial_bmad = tao.cmd("show bmad_com")
    initial_beam = tao.cmd("show beam")
    initial_space_charge = tao.cmd("show space_charge_com")
    indices = [int(i) for i in tao.lat_list(f"{START}:{END}", "ele.ix_ele")]
    heads = [tao.ele_head(str(i)) for i in indices]
    if heads[0]["name"] != START or heads[-1]["name"] != END:
        raise ValueError("Requested Bmad range was not returned")
    energy = tao.ele_gen_attribs(str(indices[0]))["E_TOT"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        segment = cheetah.Segment.from_bmad(str(lattice), dtype=torch.float64)
        segment = segment.flattened().subcell(START.lower(), END.lower())
    warning_counts = Counter(str(item.message) for item in caught)
    for element in segment.elements:
        if isinstance(element, (cheetah.Drift, cheetah.Solenoid)):
            element.tracking_method = "drift_kick_drift"
        elif not isinstance(
            element,
            (cheetah.Marker, cheetah.Multipole, cheetah.HorizontalCorrector,
             cheetah.VerticalCorrector),
        ):
            raise ValueError(f"Unsupported pre-RF element: {element.name}: {type(element)}")
    for name in ("sol1_split_0", "sol1_split_1"):
        if not isinstance(getattr(segment, name), cheetah.Solenoid):
            raise ValueError(f"Missing solenoid half {name}")
    for name in ("cq01", "sq01"):
        if not isinstance(getattr(segment, name), cheetah.Multipole):
            raise ValueError(f"Missing multipole {name}")
    if tao.ele_gen_attribs("SOL1")["KS"] != 0:
        raise ValueError("Source SOL1 is not zero; update the source case")
    for name in ("CQ01", "SQ01"):
        if tao.ele_multipoles(name)["data"]:
            raise ValueError(f"Source {name} has nonzero multipoles; update the source case")

    # A quiet, synthetic cathode bunch; it is not the measured OTR2 distribution.
    values = ndtri(qmc.Sobol(6, scramble=True, seed=20261216).random_base2(7))
    values *= np.array([2e-5, 2e-6, 2e-5, 2e-6, 3e-4, 1e-4])
    particles = torch.ones((128, 7), dtype=torch.float64)
    particles[:, :6] = torch.from_numpy(values)
    charges = torch.full((128,), 250e-12 / 128, dtype=torch.float64)
    beam = cheetah.ParticleBeam(
        particles=particles,
        energy=torch.tensor(energy, dtype=torch.float64),
        particle_charges=charges,
        dtype=torch.float64,
    )
    coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
    roundtrip, roundtrip_energy = bmad_to_cheetah_coords(coords, p0c, beam.species.mass_eV)
    np.testing.assert_allclose(roundtrip.numpy(), particles.numpy(), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(roundtrip_energy.item(), energy, rtol=1e-14)
    input_path = output / "input.bmad"
    np.savetxt(
        input_path,
        coords.numpy(),
        fmt="%.17g",
        header=(
            f"species = electron\np0c = {p0c.item():.17g}\nstate = alive\n"
            f"charge_tot = {beam.total_charge.item():.17g}\n! x px y py z pz"
        ),
        comments="#",
    )
    for command in (
        "set global lattice_calc_on = F",
        f"set beam_init position_file = {input_path}",
        "set beam_init n_particle = 128",
        "set beam_init n_bunch = 1",
        f"set beam_init track_start = {START}",
        f"set beam_init track_end = {END}",
        f"set beam saved_at = {START},{END}",
        "set beam always_reinit = F",
    ):
        tao.cmd(command)
    for switch in SWITCHES:
        tao.cmd(f"set bmad_com {switch} = F")
    effective_bmad = tao.cmd("show bmad_com")
    model_path = output / "pre_rf_candidate.json"
    save_cheetah_model(segment, str(model_path), info="Pre-RF candidate; see report.json for validation")
    restored = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    with torch.no_grad():
        np.testing.assert_allclose(
            restored(beam).particles.numpy(), segment(beam).particles.numpy(),
            rtol=1e-12, atol=1e-14,
        )

    cases = {}
    arrays = {
        "input": particles.numpy(),
        "charge": charges.numpy(),
        "particle_index": np.arange(128),
    }
    for case, (ks, cq, sq) in CASES.items():
        for name, strength in (("SOL1", ks), ("CQ01", cq), ("SQ01", sq)):
            attribute = "ks" if name == "SOL1" else "k1l"
            tao.cmd(f"set ele {name} {attribute} = {strength}")
        segment.sol1_split_0.k = torch.tensor(ks / 2, dtype=torch.float64)
        segment.sol1_split_1.k = torch.tensor(ks / 2, dtype=torch.float64)
        segment.cq01.polynom_b[1] = cq
        segment.sq01.polynom_b[1] = sq
        tao.track_beam(use_progress_bar=False)
        with torch.no_grad():
            tracked = segment(beam)
        result = {}
        for point, expected in ((START, beam), (END, tracked)):
            head = tao.ele_head(point)
            key = str(head["ix_ele"])
            state = tao.bunch1(key, "state")
            if len(state) != 128 or not np.all(state == 1):
                raise ValueError(f"Lost or missing Bmad particles at {point}")
            np.testing.assert_allclose(tao.bunch1(key, "charge"), charges.numpy(), rtol=1e-12, atol=0)
            source_coords = np.stack(
                [tao.bunch1(key, name) for name in ("x", "px", "y", "py", "z", "pz")],
                axis=-1,
            )
            momentum = tao.bunch1(key, "p0c")
            np.testing.assert_allclose(momentum, momentum[0], rtol=1e-14)
            converted, reference_energy = bmad_to_cheetah_coords(
                torch.from_numpy(source_coords),
                torch.tensor(momentum[0], dtype=torch.float64),
                beam.species.mass_eV,
            )
            np.testing.assert_allclose(expected.energy.item(), reference_energy.item(), rtol=1e-12)
            a = expected.particles[:, :6].numpy()
            b = converted[:, :6].numpy()
            error = a - b
            rms = np.sqrt(np.mean(error**2, axis=0))
            maximum = np.max(np.abs(error), axis=0)
            passed = bool(np.isfinite(error).all() and np.all(rms <= FLOORS) and np.all(maximum <= 5 * FLOORS))
            result[point] = {
                "s_m": head["s"],
                "reference_energy_eV": reference_energy.item(),
                "rms_error": rms.tolist(),
                "max_absolute_error": maximum.tolist(),
                "rms_energy_error_eV": float(rms[5] * momentum[0]),
                "max_energy_error_eV": float(maximum[5] * momentum[0]),
                "passed": passed,
                "cheetah_moments": moments(a, charges.numpy()),
                "bmad_moments": moments(b, charges.numpy()),
            }
            arrays[f"cheetah_{case}_{point}"] = a
            arrays[f"bmad_{case}_{point}"] = b
            arrays[f"bmad_coordinates_{case}_{point}"] = source_coords
        response = None
        if case != "source":
            response = float(np.max(np.abs(arrays[f"bmad_{case}_{END}"] - arrays[f"bmad_source_{END}"])))
        cases[case] = {
            "bmad_ks_per_m": ks,
            "normal_k1l_per_m": cq,
            "skew_k1l_per_m": sq,
            "max_response": response,
            "passed": all(item["passed"] for item in result.values()) and (response is None or response > 1e-7),
            "results": result,
        }
    np.savez_compressed(output / "particles.npz", **arrays)
    for point in (START, END):
        plot_phase_space(
            output / f"phase_space_{point}.png",
            arrays[f"bmad_source_{point}"],
            arrays[f"cheetah_source_{point}"],
        )
    report = {
        "scope": [START, END],
        "status": "preliminary pre-RF transport only; TD11 and END not verified",
        "passed": all(item["passed"] for item in cases.values()),
        "coordinates": ["x_m", "px_over_p0", "y_m", "py_over_p0", "tau_m", "delta"],
        "rms_absolute_floors": FLOORS.tolist(),
        "max_absolute_limits": (5 * FLOORS).tolist(),
        "beam": {"particle_count": 128, "charge_C": 250e-12, "seed": 20261216, "reference_energy_eV": energy},
        "particle_identity": "Array order; input coordinates checked at CATHODE. Tao bunch1 does not expose particle IDs.",
        "twiss_convention": "Charge-magnitude weighted projected population covariance of (x, px/p0) and (y, py/p0); dispersion included.",
        "physics": "nonlinear pre-RF transport only; CSR, wakes, radiation, aperture and space charge off",
        "cases": cases,
        "initial_bmad_com": initial_bmad,
        "initial_beam": initial_beam,
        "initial_space_charge_com": initial_space_charge,
        "effective_bmad_com": effective_bmad,
        "bmad_elements": [{"index": h["ix_ele"], "name": h["name"], "type": h["key"], "s_m": h["s"]} for h in heads],
        "import_warnings": [{"message": message, "count": count} for message, count in warning_counts.items()],
        "provenance": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cheetah_path": str(Path(cheetah.__file__).resolve()),
            "bmad_version": record["version"],
            "bmad_build": record["build"],
            "tao_library": str(library),
            "tao_library_sha256": sha256(library),
            "bmad_package_shared_library_sha256": library_hashes,
            "init_sha256": sha256(init),
            "lattice_entry_sha256": sha256(lattice),
            "lcls_bmad_source_sha256": source_hashes(root / "bmad", "*.bmad"),
            "cheetah_python_source_sha256": source_hashes(Path(cheetah.__file__).parent, "*.py"),
            "runner_sha256": sha256(Path(__file__)),
            "input_sha256": sha256(input_path),
            "candidate_sha256": sha256(model_path),
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "passed": report["passed"],
        "cases": {name: case["passed"] for name, case in cases.items()},
    }, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
