"""Time experimental pyDFCSR tracking and compare aligned retained particles."""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

import cheetah
import pyDFCSR_2D.csr1d as csr1d
from validate_injector import sha256, source_hashes
from validate_lcls import physical


def metrics(actual, expected):
    delta = actual - expected
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite particle residual")
    return {
        "rms": np.sqrt(np.mean(delta**2, axis=1)).tolist(),
        "maximum": np.max(np.abs(delta), axis=1).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--lcls-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-elements", type=int)
    args = parser.parse_args()
    if args.warmups < 1 or args.repeats < 1:
        parser.error("At least one warmup and repeat are required")
    if any(os.environ.get(key) != "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")
    torch.set_num_threads(1)
    config = json.loads((args.candidate / "conversion.json").read_text())
    validated = json.loads((args.validation / "report.json").read_text())
    model_path = args.candidate / "cathode_end_candidate.json"
    if (
        config["scope"] != ["CATHODE", "END"]
        or config["wake_convention"] != "bmad"
        or validated["csr_bins"] != 32
        or validated["csr_steps_per_source_piece"] != 1
        or sha256(model_path) != config["provenance"]["model_sha256"]
        or sha256(model_path) != validated["provenance"]["candidate_sha256"]
        or source_hashes(Path(cheetah.__file__).parent, "*.py")
        != config["provenance"]["cheetah_python_source_sha256"]
        or source_hashes(args.lcls_root / "bmad", "*.bmad")
        != config["provenance"]["lcls_bmad_source_sha256"]
    ):
        raise ValueError("Model, physics settings or source provenance mismatch")
    alignment = config["alignment"]
    points = [point for point in alignment if point is not None]
    saved_points = validated["cases"]["both"]["per_exit"]
    if len(points) != len(saved_points) or any(
        any(point[key] != saved[key] for key in ("index", "name", "type", "s_m"))
        for point, saved in zip(points, saved_points, strict=True)
    ):
        raise ValueError("Baseline and candidate checkpoint alignment differ")
    with np.load(args.validation / "particles.npz", allow_pickle=False) as data:
        particles = data["input"].copy()
        charges = data["charges"].copy()
        references = {
            key: data[key].copy()
            for key in (
                "cheetah_both", "cheetah_energy_both", "cheetah_off",
                "cheetah_energy_off", "bmad_both", "bmad_energy_both",
                "bmad_off", "bmad_energy_off",
            )
        }
    if particles.shape != (128, 7) or charges.shape != (128,):
        raise ValueError("Expected the retained 128-particle launch")
    segment = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    splits = config["csr_split_points"]
    if len(segment.elements) != len(alignment) or len(splits) != len(alignment):
        raise ValueError("Model, alignment and CSR split counts differ")
    cavities = [e for e in segment.elements if isinstance(e, cheetah.Cavity)]
    wakes = [e for e in segment.elements if isinstance(e, cheetah.LongitudinalWake)]
    for cavity in cavities:
        cavity.wake = cavity.wake_modes is not None
    for wake in wakes:
        wake.wake = True
    if sum(c.wake for c in cavities) != 297 or len(wakes) != 3:
        raise ValueError("Unexpected wake inventory")
    n = len(alignment) if args.max_elements is None else args.max_elements
    if not 1 <= n <= len(alignment):
        parser.error("max-elements must be within the model")
    if n < len(alignment):
        segment = cheetah.Segment(segment.elements[:n])
        splits = splits[:n]
        alignment = alignment[:n]
    beam = cheetah.ParticleBeam(
        torch.from_numpy(particles),
        torch.tensor(6e6, dtype=torch.float64),
        torch.from_numpy(charges),
        dtype=torch.float64,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    warmups, samples = [], []
    saved_particles = saved_energies = None
    for iteration in range(args.warmups + args.repeats):
        captured, energies = [], []
        start = time.perf_counter()
        with torch.no_grad():
            iterator = segment.beam_along_segment_with_csr(
                beam, 32, 1, splits, csr_model="pydfcsr_1d"
            )
            next(iterator)
            for index, outgoing in enumerate(iterator):
                if iteration == 0 and alignment[index] is not None:
                    captured.append(outgoing.particles[:, :6].numpy().copy())
                    energies.append(outgoing.energy.item())
        elapsed = time.perf_counter() - start
        if outgoing.num_particles != 128 or not torch.all(outgoing.survival_probabilities == 1):
            raise ValueError("Unexpected particle loss")
        np.testing.assert_array_equal(outgoing.particle_charges.numpy(), charges)
        if iteration == 0:
            saved_particles = np.stack(captured)
            saved_energies = np.array(energies)
        else:
            np.testing.assert_array_equal(outgoing.particles[:, :6].numpy(), saved_particles[-1])
            np.testing.assert_equal(outgoing.energy.item(), saved_energies[-1])
        (warmups if iteration < args.warmups else samples).append(elapsed)
        print(f"iteration {iteration + 1}: {elapsed:.3f} s", flush=True)
    count = len(saved_energies)
    if count != sum(point is not None for point in alignment):
        raise ValueError("Missing aligned exits")
    mass = beam.species.mass_eV.item()
    actual = physical(saved_particles, saved_energies[:, None], mass)
    comparisons = {}
    for code in ("cheetah", "bmad"):
        expected = physical(
            references[f"{code}_both"][:count],
            references[f"{code}_energy_both"][:count, None],
            mass,
        )
        off = physical(
            references[f"{code}_off"][:count],
            references[f"{code}_energy_off"][:count, None],
            mass,
        )
        own_off = physical(
            references["cheetah_off"][:count],
            references["cheetah_energy_off"][:count, None],
            mass,
        )
        comparisons[code] = {
            "residual": metrics(actual, expected),
            "induced_signal_residual": metrics(actual - own_off, expected - off),
            "endpoint_centroid": np.mean(expected[-1], axis=0).tolist(),
            "endpoint_sigma": np.std(expected[-1], axis=0).tolist(),
        }
    np.savez_compressed(
        args.output / "particles.npz",
        input=particles, charges=charges, particles=saved_particles,
        reference_energy=saved_energies, particle_index=np.arange(len(particles)),
    )
    report = {
        "scope": ["CATHODE", "END" if n == len(config["alignment"]) else f"element {n}"],
        "physics": "native nonlinear transport, RF, Taylor maps, longitudinal wakes, pyDFCSR 1D",
        "model_disclaimer": "Different ultrarelativistic isolated-bend CSR model; not equivalent to native Cheetah or Bmad.",
        "csr_bins": 32, "csr_steps_per_source_piece": 1,
        "nsmooth": 0, "kick_interpolation": "linear",
        "kick_energy": "local reference energy", "kick_interval": "arc length",
        "bend_weight_safety_limit_cells": 1_000_000,
        "particles": 128, "charge_C": float(charges.sum()),
        "warmup_seconds": warmups, "measured_seconds": samples,
        "median_seconds": float(np.median(samples)),
        "units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
        "points": [point for point in alignment if point is not None],
        "comparisons": comparisons,
        "endpoint_centroid": np.mean(actual[-1], axis=0).tolist(),
        "endpoint_sigma": np.std(actual[-1], axis=0).tolist(),
        "provenance": {
            "model_sha256": sha256(model_path),
            "conversion_sha256": sha256(args.candidate / "conversion.json"),
            "baseline_report_sha256": sha256(args.validation / "report.json"),
            "baseline_particles_sha256": sha256(args.validation / "particles.npz"),
            "script_sha256": sha256(Path(__file__)),
            "cheetah_import": str(Path(cheetah.__file__).resolve()),
            "pydfcsr_csr1d": str(Path(csr1d.__file__).resolve()),
            "pydfcsr_csr1d_sha256": sha256(Path(csr1d.__file__)),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "dtype": "float64", "device": "cpu", "threads": 1,
        },
    }
    with (args.output / "report.json").open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"median: {report['median_seconds']:.3f} s; saved {count} aligned exits", flush=True)


if __name__ == "__main__":
    main()
