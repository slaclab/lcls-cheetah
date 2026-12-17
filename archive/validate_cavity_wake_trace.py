"""Trace packaged Bmad's unsplit cavity wake references without changing its libraries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from cheetah.particles.species import electron_mass_eV
from archive.validate_end_wake_replays import metrics
from validate_injector import sha256, verify_bmad_libraries


CASES = {
    "K21_3C": ("k21-3c-rf-normalization-002", "end-wake-replays-004"),
    "K21_3D": ("k21-3d-rf-normalization-001", "linac-wake-replays-001"),
    "K21_4B": ("k21-4b-rf-normalization-001", "linac-wake-replays-001"),
    "K22_1A": ("k22-1a-rf-normalization-001", "linac-wake-replays-001"),
}
STEPS = (499, 500, 999, 1000, 2000)
REPRODUCTION_MAX = np.array([1e-12] * 5 + [1e-3])
PAIR_RMS_EV = 1e-4
PAIR_MAX_EV = 1e-3
MOMENTUM_REFERENCE_EV = 1e-4


def direct_mode_potential(z, charges, modes):
    """Unbinned causal pair sum, including the half-strength self term."""
    z, charges, modes = np.asarray(z), np.asarray(charges), np.asarray(modes)
    if (
        z.ndim != 1 or charges.shape != z.shape or modes.ndim != 2 or modes.shape[1] != 4
        or not all(np.isfinite(value).all() for value in (z, charges, modes))
        or np.any(charges <= 0) or len(np.unique(z)) != len(z)
    ):
        raise ValueError("Pair sum requires finite, distinct longitudinal positions and positive charges")
    distance = z[None, :] - z[:, None]
    causal = distance > 0
    distance = np.maximum(distance, 0)
    kernel = sum(
        amp * np.exp(-damp * distance) * np.sin(2 * np.pi * phase - k * distance)
        for amp, damp, k, phase in modes
    )
    weight = causal.astype(float) + 0.5 * np.eye(len(z))
    return (kernel * weight) @ charges


def reproduction(actual, expected):
    error = actual - expected
    maximum = np.max(np.abs(error), axis=0)
    return {
        "rms": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "maximum": maximum.tolist(),
        "passed": bool(np.isfinite(error).all() and np.all(maximum <= REPRODUCTION_MAX)),
    }


def read_trace(directory, steps, cavity):
    prefix = directory / f"trace-{steps}-on"
    with prefix.with_name(prefix.name + "-reference.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or rows[0]["element"] != cavity or rows[0]["owner"] != cavity:
        raise ValueError(f"Expected exactly one unsplit {cavity} wake event: {rows}")
    raw = rows[0]
    reference = {
        key: value if key in ("element", "owner") else
        value == "T" if key == "scale_with_length" else float(value)
        for key, value in raw.items()
    }
    with prefix.with_name(prefix.name + "-particles.csv").open() as stream:
        particles = list(csv.DictReader(stream))
    events = {}
    for event in ("before", "after"):
        selected = [row for row in particles if row["event"] == event]
        events[event] = {
            key: np.array([float(row[key]) for row in selected])
            for key in ("particle", "p0c", "beta", "z", "pz", "charge", "px", "py", "state")
        }
    if len(events["before"]["pz"]) == 0:
        raise ValueError("Empty wake trace")
    return reference, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    prefix = args.bmad_prefix.resolve()
    source = Path(__file__).parent / "diagnostics/cavity_wake_trace.f90"
    hook = output / "libcavity_wake_trace.so"
    command = [
        str(args.compiler.resolve()), "-shared", "-fPIC", "-O0", "-g", "-fcheck=all",
        "-fdollar-ok", "-ffree-line-length-none", f"-I{prefix / 'include/bmad'}",
        f"-I{prefix / 'include'}", f"-J{output}", str(source.resolve()),
        f"-L{prefix / 'lib'}", f"-Wl,-rpath,{prefix / 'lib'}", "-ltao", "-o", str(hook),
    ]
    subprocess.run(command, check=True)
    compiler_version = subprocess.check_output([str(args.compiler), "--version"], text=True)
    model_path = args.candidate.resolve() / "cathode_end_candidate.json"
    model = json.loads(model_path.read_text())
    report = {
        "status": "local unsplit cavity diagnostics; not full-line validation or a model fix",
        "budgets": {
            "reproduction_max": REPRODUCTION_MAX.tolist(), "pair_rms_eV": PAIR_RMS_EV,
            "pair_max_eV": PAIR_MAX_EV, "reference_momentum_eV": MOMENTUM_REFERENCE_EV,
        },
        "provenance": {
            "bmad_package": package, "tao_library": str(library),
            "bmad_package_shared_library_sha256": library_hashes,
            "candidate_sha256": sha256(model_path), "hook_source_sha256": sha256(source),
            "hook_library_sha256": sha256(hook), "runner_sha256": sha256(Path(__file__)),
            "rf_worker_sha256": sha256(Path(__file__).with_name("validate_k21_wake_rf_steps.py")),
            "compiler_version": compiler_version, "compile_command": command,
        },
        "cases": {},
    }

    def run_worker(cavity, steps, wake, directory, input_path, mode="active", shift=0.0):
        subprocess.run([
            sys.executable, "-m", "archive.validate_k21_wake_rf_steps",
            "--lcls-root", str(args.lcls_root.resolve()), "--bmad-prefix", str(prefix),
            "--candidate", str(args.candidate.resolve()), "--input", str(input_path),
            "--output", str(directory), "--cavity", cavity, "--worker", str(steps),
            "--wake", wake, "--trace-library", str(hook), "--trace-mode", mode,
            f"--upstream-drift-shift={shift}",
        ], check=True)
        with np.load(directory / f"bmad-{steps}-{wake}.npz") as saved:
            return {key: saved[key].copy() for key in saved.files}

    def analyze(cavity, steps, directory, old_case, modes, charges, boundaries):
        reference, events = read_trace(directory, steps, cavity)
        before, after = events["before"], events["after"]
        for key in before:
            if key != "pz":
                np.testing.assert_array_equal(before[key], after[key])
        np.testing.assert_array_equal(before["particle"], np.arange(1, len(charges) + 1))
        np.testing.assert_allclose(before["charge"], charges, rtol=1e-14, atol=0)
        np.testing.assert_array_equal(before["state"], np.ones(len(charges)))
        np.testing.assert_array_equal(before["p0c"], np.full(len(charges), before["p0c"][0]))
        potential = direct_mode_potential(before["z"], charges, modes) * reference["amp_scale"]
        if reference["scale_with_length"]:
            potential *= reference["owner_length"]
        observed = -(after["pz"] - before["pz"]) * reference["owner_p0c"]
        error = observed - potential
        local = float(before["p0c"][0])
        start_energy, end_energy = float(boundaries["energy_start"]), float(boundaries["energy_end"])
        half_step = (end_energy - start_energy) / (2 * steps) if steps % 2 == 0 else 0.0
        pre_energy = (start_energy + end_energy) / 2 - half_step
        post_energy = (start_energy + end_energy) / 2 + half_step
        if "cheetah_pre_midpoint_reference_energy_eV" in old_case:
            np.testing.assert_allclose(
                [pre_energy, post_energy],
                [old_case["cheetah_pre_midpoint_reference_energy_eV"],
                 old_case["cheetah_post_midpoint_reference_energy_eV"]],
                rtol=0, atol=MOMENTUM_REFERENCE_EV,
            )
        mass = electron_mass_eV
        pre, post = (float(np.sqrt(energy**2 - mass**2)) for energy in (pre_energy, post_energy))
        # Compare both predictions; odd step counts intentionally have identical references.
        matches = [name for name, value in (("pre_midpoint", pre), ("post_midpoint", post))
                   if abs(local - value) <= MOMENTUM_REFERENCE_EV]
        reference_error = local - reference["rf_p0c"]
        return {
            "reference": reference, "local_p0c_eV": local,
            "local_minus_rf_prediction_eV": reference_error,
            "local_minus_pre_midpoint_eV": local - pre,
            "local_minus_post_midpoint_eV": local - post,
            "matching_midpoint_choices": matches,
            "effective_physical_kick_scale": local / reference["owner_p0c"],
            "pair_sum": {
                "signal_rms_eV": float(np.sqrt(np.mean(potential**2))),
                "error_rms_eV": float(np.sqrt(np.mean(error**2))),
                "error_max_eV": float(np.max(np.abs(error))),
                "passed": bool(np.sqrt(np.mean(error**2)) <= PAIR_RMS_EV
                               and np.max(np.abs(error)) <= PAIR_MAX_EV),
            },
            "reference_prediction_passed": bool(abs(reference_error) <= MOMENTUM_REFERENCE_EV and matches),
        }

    for cavity, (scan_name, replay_name) in CASES.items():
        baseline = args.runs.resolve() / scan_name
        input_path = args.runs.resolve() / replay_name / f"{cavity}-off.npz"
        old_report = json.loads((baseline / "report.json").read_text())
        if old_report["input_sha256"] != sha256(input_path):
            raise ValueError("Replay input no longer matches the RF scan")
        if old_report["bmad_package_shared_library_sha256"] != library_hashes:
            raise ValueError("Baseline used a different Bmad package")
        with np.load(input_path) as saved:
            charges = saved["charges"].copy()
        kind, attributes = model["elements"][cavity.lower()]
        if kind != "Cavity":
            raise ValueError("Expected a cavity model")
        modes = np.array(attributes["wake_modes"], dtype=float)
        directory = output / cavity
        directory.mkdir()
        passive = directory / "passive"
        passive.mkdir()
        shift_directories = {}
        for shift in (-1e-6, 1e-6):
            shifted = directory / f"shift-{shift:+g}"
            shifted.mkdir()
            shift_directories[shift] = shifted
        with ThreadPoolExecutor(max_workers=4) as executor:
            jobs = {
                ("baseline", steps, wake): executor.submit(
                    run_worker, cavity, steps, wake, directory, input_path,
                )
                for steps in STEPS for wake in ("off", "on")
            }
            jobs["passive"] = executor.submit(
                run_worker, cavity, 1000, "on", passive, input_path, mode="passive",
            )
            for shift, shifted in shift_directories.items():
                for wake in ("off", "on"):
                    jobs[("shift", shift, wake)] = executor.submit(
                        run_worker, cavity, 1000, wake, shifted, input_path, shift=shift,
                    )
            results_by_job = {key: job.result() for key, job in jobs.items()}
        cases = {}
        for steps in STEPS:
            reproduced = {}
            for wake in ("off", "on"):
                actual = results_by_job[("baseline", steps, wake)]
                with np.load(baseline / f"bmad-{steps}-{wake}.npz") as expected:
                    reproduced[wake] = reproduction(actual["result"], expected["result"])
                    reproduced[wake]["historical_boundary_reference_available"] = "p0c_start" in expected.files
                    for key in ("p0c_start", "p0c_end", "energy_start", "energy_end"):
                        if key in expected.files:
                            np.testing.assert_equal(actual[key], expected[key])
            cases[str(steps)] = analyze(
                cavity, steps, directory, old_report["cases"][str(steps)], modes, charges, actual,
            )
            cases[str(steps)]["baseline_reproduction"] = reproduced
            print(cavity, steps, cases[str(steps)]["matching_midpoint_choices"], flush=True)
        passive_actual = results_by_job["passive"]
        with np.load(directory / "bmad-1000-on.npz") as active:
            passive_check = reproduction(passive_actual["result"], active["result"])
        passive_reference, passive_events = read_trace(passive, 1000, cavity)
        active_reference, active_events = read_trace(directory, 1000, cavity)
        if passive_reference != active_reference:
            raise ValueError("Passive and active reference traces differ")
        for key in passive_events["before"]:
            np.testing.assert_array_equal(passive_events["before"][key], active_events["before"][key])
        shifts = {}
        for shift, shifted in shift_directories.items():
            results = {
                wake: results_by_job[("shift", shift, wake)]
                for wake in ("off", "on")
            }
            shift_case = analyze(
                cavity, 1000, shifted, old_report["cases"]["1000"], modes, charges, results["on"],
            )
            for wake in ("off", "on"):
                with np.load(directory / f"bmad-1000-{wake}.npz") as original:
                    shift_case[f"{wake}_exit_change"] = metrics(results[wake]["result"], original["result"])
                    for key in ("p0c_start", "p0c_end", "energy_start", "energy_end"):
                        np.testing.assert_equal(results[wake][key], original[key])
            with np.load(directory / "bmad-1000-off.npz") as original:
                shift_case["wake_off_invariance"] = reproduction(results["off"]["result"], original["result"])
            shifts[str(shift)] = shift_case
        report["cases"][cavity] = {
            "baseline_report_sha256": sha256(baseline / "report.json"),
            "input_sha256": sha256(input_path), "rf_steps": cases,
            "passive_vs_active_reproduction": passive_check,
            "upstream_DL00_length_shifts_m": shifts,
        }
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    checks = [
        result["pair_sum"]["passed"] and result["reference_prediction_passed"]
        and all(check["passed"] for check in result["baseline_reproduction"].values())
        for case in report["cases"].values() for result in case["rf_steps"].values()
    ]
    checks += [
        result["pair_sum"]["passed"] and result["reference_prediction_passed"]
        and result["wake_off_invariance"]["passed"]
        for case in report["cases"].values() for result in case["upstream_DL00_length_shifts_m"].values()
    ]
    checks += [case["passive_vs_active_reproduction"]["passed"] for case in report["cases"].values()]
    report["passed"] = all(checks)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for cavity, case in report["cases"].items():
        steps = np.array([int(key) for key in case["rf_steps"]])
        values = list(case["rf_steps"].values())
        axes[0].plot(steps, [v["local_minus_pre_midpoint_eV"] for v in values], "o-", label=cavity)
        axes[1].plot(steps, [v["pair_sum"]["error_rms_eV"] for v in values], "o-", label=cavity)
    axes[0].set_ylabel("Observed local p0c - pre-midpoint [eV]")
    axes[1].set_ylabel("Direct pair-sum RMS error [eV]")
    axes[1].set_xlabel("RF steps")
    for axis in axes:
        axis.grid(True)
        axis.legend()
    fig.savefig(output / "wake_reference_trace.png", dpi=160)
    plt.close(fig)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "output": str(output)}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
