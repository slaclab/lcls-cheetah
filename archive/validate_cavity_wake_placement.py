"""Test whether absolute-position roundoff changes an unsplit cavity wake kick."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from archive.validate_cavity_wake_trace import (
    CASES, MOMENTUM_REFERENCE_EV, PAIR_MAX_EV, PAIR_RMS_EV,
    direct_mode_potential, read_trace, reproduction,
)
from archive.validate_end_wake_replays import metrics
from validate_injector import sha256, verify_bmad_libraries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--trace-run", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = args.trace_run.resolve()
    original = json.loads((baseline / "report.json").read_text())
    _, _, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    model_path = args.candidate.resolve() / "cathode_end_candidate.json"
    model = json.loads(model_path.read_text())
    hook = baseline / "libcavity_wake_trace.so"
    if (
        not original["passed"]
        or original["provenance"]["candidate_sha256"] != sha256(model_path)
        or original["provenance"]["bmad_package_shared_library_sha256"] != library_hashes
        or original["provenance"]["hook_library_sha256"] != sha256(hook)
        or original["provenance"]["rf_worker_sha256"] != sha256(worker)
    ):
        raise ValueError("Placement control requires the unchanged passing trace baseline")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    commands = []

    def run(cavity, wake):
        destination = output / cavity
        replay = args.runs.resolve() / CASES[cavity][1] / f"{cavity}-off.npz"
        if sha256(replay) != original["cases"][cavity]["input_sha256"]:
            raise ValueError("Replay input differs from trace baseline")
        command = [
            sys.executable, "-m", "archive.validate_k21_wake_rf_steps", "--lcls-root", str(args.lcls_root.resolve()),
            "--bmad-prefix", str(args.bmad_prefix.resolve()), "--candidate", str(args.candidate.resolve()),
            "--input", str(replay), "--output", str(destination), "--cavity", cavity,
            "--worker", "1000", "--wake", wake, "--trace-library", str(hook),
            "--trace-mode", "active", "--upstream-drift-shift=16",
        ]
        subprocess.run(command, check=True)
        return command

    cavities = ("K21_3D", "K22_1A")
    for cavity in cavities:
        (output / cavity).mkdir()
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = [executor.submit(run, cavity, wake) for cavity in cavities for wake in ("off", "on")]
        commands = [job.result() for job in jobs]
    report = {
        "status": "local Bmad-versus-Bmad placement control; no model or installed library changes",
        "upstream_DL00_length_shift_m": 16.0,
        "scope": "Identical saved launch particles after the changed drift; only absolute placement is changed in the replay.",
        "trace_report_sha256": sha256(baseline / "report.json"),
        "script_sha256": sha256(Path(__file__)),
        "commands": commands,
        "budgets": {
            "pair_rms_eV": PAIR_RMS_EV, "pair_max_eV": PAIR_MAX_EV,
            "reference_momentum_eV": MOMENTUM_REFERENCE_EV,
            "wake_off_invariance": original["budgets"]["reproduction_max"],
        },
        "cases": {},
    }
    for cavity in cavities:
        reference, events = read_trace(output / cavity, 1000, cavity)
        before, after = events["before"], events["after"]
        base_reference, base_events = read_trace(baseline / cavity, 1000, cavity)
        for key in before:
            if key != "pz":
                np.testing.assert_array_equal(before[key], after[key])
        for key in ("particle", "charge", "state"):
            np.testing.assert_array_equal(before[key], base_events["before"][key])
        if reference["owner_p0c"] != base_reference["owner_p0c"]:
            raise ValueError("Placement changed the wake owner's reference momentum")
        modes = np.array(model["elements"][cavity.lower()][1]["wake_modes"])
        potential = direct_mode_potential(before["z"], before["charge"], modes) * reference["amp_scale"]
        if reference["scale_with_length"]:
            potential *= reference["owner_length"]
        actual = -(after["pz"] - before["pz"]) * reference["owner_p0c"]
        pair_error = actual - potential
        reference_error = float(np.max(np.abs(before["p0c"] - reference["rf_p0c"])))
        changes = {}
        for wake in ("off", "on"):
            with np.load(output / cavity / f"bmad-1000-{wake}.npz") as new, np.load(
                baseline / cavity / f"bmad-1000-{wake}.npz",
            ) as old:
                for key in ("p0c_start", "p0c_end", "energy_start", "energy_end"):
                    np.testing.assert_equal(new[key], old[key])
                changes[wake] = metrics(new["result"], old["result"])
                if wake == "off":
                    off_check = reproduction(new["result"], old["result"])
        side_changed = reference["rf_index"] != base_reference["rf_index"]
        pair_rms = float(np.sqrt(np.mean(pair_error**2)))
        pair_max = float(np.max(np.abs(pair_error)))
        report["cases"][cavity] = {
            "baseline_reference": base_reference, "shifted_reference": reference,
            "baseline_local_p0c_eV": float(base_events["before"]["p0c"][0]),
            "shifted_local_p0c_eV": float(before["p0c"][0]),
            "rf_midpoint_side_changed": side_changed,
            "rf_reference_prediction_error_eV": reference_error,
            "pair_sum_error_rms_eV": pair_rms, "pair_sum_error_max_eV": pair_max,
            "shifted_minus_original_exit": changes, "wake_off_invariance": off_check,
            "passed": bool(side_changed and off_check["passed"] and reference_error <= MOMENTUM_REFERENCE_EV
                           and pair_rms <= PAIR_RMS_EV and pair_max <= PAIR_MAX_EV),
        }
    report["passed"] = all(case["passed"] for case in report["cases"].values())
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({name: case for name, case in report["cases"].items()}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
