"""Refine CSR from the cathode through BC2 without discarding history."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc

import cheetah
from cheetah.utils.bmadx import cheetah_to_bmad_coords
from archive.validate_end_wake_replays import LIMITS, metrics, point_index
from validate_injector import SWITCHES, sha256, source_hashes, verify_bmad_libraries
from validate_l0a import read_bmad
from validate_lcls import physical


POINTS = ("BC1CEND", "TD11", "BX23#2", "BX24#2", "BC2CEND", "D21W")
BINS = (16, 32, 64)
STEPS = (1, 2, 4)
SOBOL_SEED = 20261216
SOURCE_SIGMAS = np.array([2e-5, 2e-6, 2e-5, 2e-6, 3e-4, 1e-4])


def expanded_input(particles, charges, power):
    if particles.shape != (128, 7) or charges.shape != (128,):
        raise ValueError("Particle-count scan requires the original 128-particle input")
    if power < 7 or power > 20:
        raise ValueError("Sobol power must be between 7 and 20")
    values = ndtri(qmc.Sobol(6, scramble=True, seed=SOBOL_SEED).random_base2(power))
    values *= SOURCE_SIGMAS
    result = np.ones((len(values), 7), dtype=np.float64)
    result[:, :6] = values
    np.testing.assert_array_equal(result[:128], particles)
    np.testing.assert_allclose(charges, charges[0], rtol=0, atol=0)
    return result, np.full(len(values), charges.sum() / len(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--particle-power", type=int, help="nested Sobol bunch size 2**power")
    parser.add_argument("--bins", type=int, nargs="+", default=list(BINS))
    parser.add_argument("--refine-bin", type=int, default=32)
    parser.add_argument("--cheetah-refine-steps", type=int, nargs="+", default=list(STEPS))
    parser.add_argument(
        "--bmad-refine-steps", type=float, nargs="+", default=[],
        help="additional Bmad csr_ds_step values in metres, in decreasing order",
    )
    args = parser.parse_args()
    if (
        len(args.bins) < 2 or any(count < 8 for count in args.bins)
        or any(a >= b for a, b in zip(args.bins, args.bins[1:]))
        or args.refine_bin not in args.bins
    ):
        parser.error("CSR bins must contain at least two increasing values >= 8 and include --refine-bin")
    if (
        not args.cheetah_refine_steps or args.cheetah_refine_steps[0] != 1
        or any(a >= b for a, b in zip(args.cheetah_refine_steps, args.cheetah_refine_steps[1:]))
    ):
        parser.error("Cheetah CSR steps must start at 1 and be strictly increasing")
    if (
        any(not np.isfinite(step) or step <= 0 for step in args.bmad_refine_steps)
        or any(a <= b for a, b in zip(args.bmad_refine_steps, args.bmad_refine_steps[1:]))
    ):
        parser.error("Bmad CSR steps must be positive, finite, and strictly decreasing")
    root = args.lcls_root.resolve()
    model_path = args.candidate.resolve() / "cathode_end_candidate.json"
    config = json.loads((model_path.parent / "conversion.json").read_text())
    report = json.loads((args.run / "report.json").read_text())
    if config["scope"] != ["CATHODE", "END"] or report["scope"] != config["scope"]:
        raise ValueError("Expected an END model and full-line comparison")
    if sha256(model_path) != config["provenance"]["model_sha256"] or sha256(model_path) != report["provenance"]["candidate_sha256"]:
        raise ValueError("Candidate model does not match the saved comparison")
    if sha256(args.input) != report["provenance"]["input_sha256"]:
        raise ValueError("Input does not match the saved comparison")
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
    if str(library) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("The requested Tao library is not mapped")
    model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    aligned, splits = config["alignment"], config["csr_split_points"]
    if len(model.elements) != len(aligned) or len(aligned) != len(splits):
        raise ValueError("Candidate alignment does not match its elements")
    matches = {name: [i for i, point in enumerate(aligned) if point is not None and point["name"] == name] for name in POINTS}
    if any(len(indices) != 1 for indices in matches.values()):
        raise ValueError(f"Missing or ambiguous BC2 checkpoints: {matches}")
    selected = {indices[0]: name for name, indices in matches.items()}
    end_index = matches[POINTS[-1]][0]
    segment = cheetah.Segment(model.elements[:end_index + 1])
    for element in model.elements:
        if isinstance(element, (cheetah.Cavity, cheetah.LongitudinalWake)):
            element.wake = False
        if isinstance(element, cheetah.Cavity):
            tao.cmd(f"set ele {element.name.upper()} n_rf_steps = {element.num_steps}")
            if tao.ele_gen_attribs(element.name.upper())["N_RF_STEPS"] != element.num_steps:
                raise ValueError(f"RF grid mismatch at {element.name}")
    data = np.load(args.input, allow_pickle=False)
    particles, charges = data["input"], data["charge"]
    if particles.ndim != 2 or particles.shape[1] != 7 or charges.shape != (len(particles),):
        raise ValueError("Unexpected input particle shape")
    if not np.isfinite(particles).all() or not np.isfinite(charges).all() or np.any(charges <= 0):
        raise ValueError("Invalid input particles or charge weights")
    if args.particle_power is not None:
        particles, charges = expanded_input(particles, charges, args.particle_power)
    if len(particles) < max(args.bins):
        raise ValueError("CSR bin count exceeds the particle count")
    energy = tao.ele_gen_attribs("CATHODE")["E_TOT"]
    beam = cheetah.ParticleBeam(
        torch.from_numpy(particles.copy()), torch.tensor(energy, dtype=torch.float64),
        torch.from_numpy(charges.copy()), dtype=torch.float64,
    )
    mass = beam.species.mass_eV.item()
    coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "source_particles.npz", input=particles, charge=charges)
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
        "set beam_init track_start = CATHODE",
        f"set beam_init track_end = {POINTS[-1]}",
        "set beam saved_at = *",
        "set beam always_reinit = F",
    ):
        tao.cmd(command)
    for switch in SWITCHES:
        tao.cmd(f"set bmad_com {switch} = F")
    for command in (
        "set bmad_com csr_and_space_charge_on = T",
        "set ele * space_charge_method = off",
        "set ele * csr_method = 1_dim",
        "set space_charge_com particle_bin_span = 2",
        "set space_charge_com n_shield_images = 0",
        "set space_charge_com ds_track_step = 0.1",
    ):
        tao.cmd(command)
    source_heads = [
        tao.ele_head(str(int(index)))
        for index in tao.lat_list("CATHODE:END", "ele.ix_ele")
    ]
    csr_step = 1 + max(head["s"] - head["s_start"] for head in source_heads)
    np.testing.assert_allclose(csr_step, report["bmad_requested_csr_ds_step_m"], rtol=0, atol=1e-12)
    if any(step >= csr_step for step in args.bmad_refine_steps):
        raise ValueError("Refined Bmad CSR steps must be smaller than the baseline step")
    csr_expected = {}
    for head in source_heads:
        length = head["s"] - head["s_start"]
        method = tao.ele_methods(str(head["ix_ele"]))
        if length > 0 and "csr_method" in method and head["key"] != "Taylor":
            tao.cmd(f"set ele {head['ix_ele']} csr_ds_step = {csr_step:.17g}")
            csr_expected[str(head["ix_ele"])] = csr_step
    baseline = np.load(args.run / "particles.npz", allow_pickle=False)
    saved = {}
    settings = {}

    bmad_runs = [(count, csr_step, f"bmad-{count}") for count in args.bins]
    bmad_runs += [
        (args.refine_bin, step, f"bmad-{args.refine_bin}-step-{i}")
        for i, step in enumerate(args.bmad_refine_steps, start=1)
    ]
    for count, step, run_name in bmad_runs:
        print(f"Bmad CSR bins={count}, step={step:g} m: CATHODE to {POINTS[-1]}", flush=True)
        if step != csr_step:
            for index in csr_expected:
                tao.cmd(f"set ele {index} csr_ds_step = {step:.17g}")
        tao.cmd(f"set space_charge_com n_bin = {count}")
        tao.track_beam(use_progress_bar=False)
        settings[run_name] = tao.cmd("show space_charge_com")
        for index in csr_expected:
            methods = tao.ele_methods(index)
            actual = tao.ele_gen_attribs(index)["CSR_DS_STEP"]
            if methods["csr_method"].lower().replace("_", "") != "1dim" or methods["space_charge_method"].lower() != "off" or not np.isclose(actual, step, rtol=1e-10, atol=1e-12):
                raise ValueError(f"Bmad CSR configuration changed at {index}")
        start, _, _, _ = read_bmad(tao, "CATHODE", beam)
        np.testing.assert_allclose(start, particles[:, :6], rtol=1e-10, atol=1e-13)
        values = {}
        for name in POINTS:
            point = aligned[matches[name][0]]
            coords, _, ref_energy, _ = read_bmad(tao, str(point["index"]), beam)
            values[name] = physical(coords, ref_energy, mass)
        saved[run_name] = values
        np.savez_compressed(output / f"{run_name}.npz", **values)

    cheetah_runs = [(count, 1) for count in args.bins]
    cheetah_runs += [(args.refine_bin, steps) for steps in args.cheetah_refine_steps[1:]]
    for count, steps in cheetah_runs:
        print(f"Cheetah CSR bins={count}, steps={steps}: CATHODE to {POINTS[-1]}", flush=True)
        values = {}
        with torch.no_grad():
            iterator = segment.beam_along_segment_with_csr(beam, count, steps, splits[:end_index + 1])
            next(iterator)
            for index, outgoing in enumerate(iterator):
                if index not in selected:
                    continue
                if outgoing.num_particles != beam.num_particles or not torch.all(outgoing.survival_probabilities == 1):
                    raise ValueError(f"Unexpected Cheetah particle loss at {selected[index]}")
                np.testing.assert_allclose(outgoing.particle_charges.numpy(), charges, rtol=1e-12, atol=0)
                values[selected[index]] = physical(outgoing.particles[:, :6].numpy(), outgoing.energy.item(), mass)
        if set(values) != set(POINTS):
            raise ValueError("Missing Cheetah checkpoint")
        saved[f"cheetah-{count}-{steps}"] = values
        np.savez_compressed(output / f"cheetah-{count}-{steps}.npz", **values)

    baseline_checks = {}
    baseline_runs = (("bmad", "bmad-32"), ("cheetah", "cheetah-32-1"))
    for code, key in baseline_runs if len(particles) == len(data["input"]) and 32 in args.bins else ():
        baseline_checks[code] = {}
        for name in POINTS:
            index = point_index(report, name)
            expected = physical(
                baseline[f"{code}_csr"][index], baseline[f"{code}_energy_csr"][index], mass
            )
            result = metrics(saved[key][name], expected)
            maximum = np.max(np.abs(saved[key][name] - expected), axis=0)
            result["strict_baseline_passed"] = bool(maximum[5] <= 1e-3 and maximum[4] <= 1e-12)
            baseline_checks[code][name] = result
    comparisons = {}
    pairs = []
    for low, high in zip(args.bins, args.bins[1:]):
        pairs += [
            (f"bmad_bins_{low}_{high}", f"bmad-{low}", f"bmad-{high}"),
            (f"cheetah_bins_{low}_{high}", f"cheetah-{low}-1", f"cheetah-{high}-1"),
        ]
    for low, high in zip(args.cheetah_refine_steps, args.cheetah_refine_steps[1:]):
        pairs.append((f"cheetah_steps_{low}_{high}", f"cheetah-{args.refine_bin}-{low}", f"cheetah-{args.refine_bin}-{high}"))
    pairs += [(f"cross_code_bins_{count}", f"bmad-{count}", f"cheetah-{count}-1") for count in args.bins]
    for label, left, right in pairs:
        comparisons[label] = {name: metrics(saved[right][name], saved[left][name]) for name in POINTS}
    previous = f"bmad-{args.refine_bin}"
    for i, _ in enumerate(args.bmad_refine_steps, start=1):
        current = f"bmad-{args.refine_bin}-step-{i}"
        comparisons[f"bmad_steps_{i - 1}_{i}"] = {
            name: metrics(saved[current][name], saved[previous][name]) for name in POINTS
        }
        previous = current
    population_moments = {
        run: {
            name: {
                "mean": np.mean(values, axis=0).tolist(),
                "std": np.std(values, axis=0).tolist(),
            }
            for name, values in snapshots.items()
        }
        for run, snapshots in saved.items()
    }
    result = {
        "status": "full-history cathode-to-BC2 refinement; not full-line convergence",
        "scope": ["CATHODE", POINTS[-1]],
        "particle_count": len(particles),
        "particle_sampling": (
            f"nested scrambled Sobol, seed {SOBOL_SEED}, 2**{args.particle_power}; "
            "first 128 coordinates reproduce the saved input"
            if args.particle_power is not None else "saved input"
        ),
        "total_charge_C": float(charges.sum()),
        "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
        "rms_limits": LIMITS.tolist(),
        "max_limits": (5 * LIMITS).tolist(),
        "bin_counts": args.bins,
        "refine_bin": args.refine_bin,
        "cheetah_steps_per_source_piece": args.cheetah_refine_steps,
        "bmad_step": csr_step,
        "bmad_step_refined": bool(args.bmad_refine_steps),
        "bmad_refine_steps_m": args.bmad_refine_steps,
        "bmad_space_charge_com": settings,
        "strict_baseline_max_energy_eV": 1e-3,
        "strict_baseline_max_tau_m": 1e-12,
        "baseline_reproduction": baseline_checks,
        "baseline_reproduction_note": (
            "not applicable: different particle count or 32-bin run omitted" if not baseline_checks else "compared with full-line saved particles"
        ),
        "comparisons": comparisons,
        "population_moments": population_moments,
        "candidate_sha256": sha256(model_path),
        "input_sha256": sha256(args.input),
        "generated_input_sha256": sha256(output / "source_particles.npz"),
        "full_run_report_sha256": sha256(args.run / "report.json"),
        "full_run_particles_sha256": sha256(args.run / "particles.npz"),
        "script_sha256": sha256(Path(__file__)),
        "bmad_package_shared_library_sha256": library_hashes,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    passed = all(
        value["strict_baseline_passed"]
        for checks in baseline_checks.values() for value in checks.values()
    ) and all(value["passed"] for comparison in comparisons.values() for value in comparison.values())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
