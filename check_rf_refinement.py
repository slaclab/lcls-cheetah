"""Check within-code RF refinement at every aligned TD11 exit."""

import argparse
import json
from pathlib import Path

import numpy as np

from validate_td11 import physical

# Independent within-code budgets, fixed before evaluating the refinement.
LIMITS = np.array([1e-9, 1e-10, 1e-9, 1e-10, 1e-10, 1.0])
BETA_RELATIVE_LIMIT = 1e-4
ALPHA_ABSOLUTE_LIMIT = 1e-4
CASES = ("off", "wake", "csr", "both")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=3, help="three runs ordered coarse to fine")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads((path / "report.json").read_text()) for path in args.runs]
    arrays = [np.load(path / "particles.npz", allow_pickle=False) for path in args.runs]
    for report in reports:
        if any(case not in report["cases"] for case in CASES):
            raise ValueError("Every run must contain all four physics cases")
    for report, data in zip(reports[1:], arrays[1:], strict=True):
        baseline = reports[0]
        for key in ("csr_bins", "csr_steps_per_source_piece", "wake_bins", "bmad_requested_csr_ds_step_m"):
            if report[key] != baseline[key]:
                raise ValueError(f"{key} changed during RF refinement")
        for key in ("input_sha256", "bmad_package_shared_library_sha256", "lcls_bmad_source_sha256", "cheetah_python_source_sha256", "runner_sha256"):
            if report["provenance"][key] != baseline["provenance"][key]:
                raise ValueError(f"{key} changed during RF refinement")
        np.testing.assert_array_equal(data["input"], arrays[0]["input"])
        np.testing.assert_array_equal(data["charges"], arrays[0]["charges"])
        first_points = [(p["index"], p["name"], p["s_m"]) for p in baseline["cases"]["off"]["per_exit"]]
        points = [(p["index"], p["name"], p["s_m"]) for p in report["cases"]["off"]["per_exit"]]
        if points != first_points:
            raise ValueError("Aligned source exits changed during RF refinement")
    for coarse, fine in zip(reports, reports[1:]):
        if coarse["rf_divisor"] <= fine["rf_divisor"]:
            raise ValueError("Runs must be ordered from coarser to finer RF grids")
        a, b = coarse["bmad_slave_rf_steps"], fine["bmad_slave_rf_steps"]
        if a.keys() != b.keys() or not all(b[name] > a[name] for name in a):
            raise ValueError("Every Bmad RF grid must be refined")

    comparisons = []
    for pair in range(2):
        previous, current = reports[pair], reports[pair + 1]
        points = previous["cases"]["off"]["per_exit"]
        checks = {}
        for code in ("bmad", "cheetah"):
            for case in CASES:
                data0, data1 = arrays[pair], arrays[pair + 1]
                mass = 510998.95
                first = physical(data0[f"{code}_{case}"], data0[f"{code}_energy_{case}"][:, None], mass)
                second = physical(data1[f"{code}_{case}"], data1[f"{code}_energy_{case}"][:, None], mass)
                error = second - first
                rms = np.sqrt(np.mean(error**2, axis=1))
                maximum = np.max(np.abs(error), axis=1)
                passed = np.all(rms <= LIMITS, axis=1) & np.all(maximum <= 5 * LIMITS, axis=1)
                ratios = np.maximum(np.max(rms / LIMITS, axis=1), np.max(maximum / (5 * LIMITS), axis=1))
                twiss_ok = True
                worst_beta, worst_alpha = 0.0, 0.0
                for p0, p1 in zip(previous["cases"][case]["per_exit"], current["cases"][case]["per_exit"], strict=True):
                    for plane in ("x", "y"):
                        t0 = p0[f"{code}_moments"]["twiss"][plane]
                        t1 = p1[f"{code}_moments"]["twiss"][plane]
                        beta_change = abs(t1["beta"] - t0["beta"]) / max(abs(t0["beta"]), 1e-12)
                        alpha_change = abs(t1["alpha"] - t0["alpha"])
                        worst_beta = max(worst_beta, beta_change)
                        worst_alpha = max(worst_alpha, alpha_change)
                        twiss_ok &= beta_change <= BETA_RELATIVE_LIMIT and alpha_change <= ALPHA_ABSOLUTE_LIMIT
                if not np.isfinite(error).all():
                    raise ValueError("Nonfinite RF refinement difference")
                worst = int(np.argmax(ratios))
                checks[f"{code}_{case}"] = {
                    "passed": bool(np.all(passed) and twiss_ok),
                    "worst_exit": {key: points[worst][key] for key in ("index", "name", "s_m")},
                    "worst_coordinate_budget_ratio": float(ratios[worst]),
                    "end_rms_change": rms[-1].tolist(),
                    "end_max_change": maximum[-1].tolist(),
                    "max_relative_beta_change": worst_beta,
                    "max_absolute_alpha_change": worst_alpha,
                }
        comparisons.append({
            "coarse": str(args.runs[pair]),
            "fine": str(args.runs[pair + 1]),
            "coarse_rf_divisor": previous["rf_divisor"],
            "fine_rf_divisor": current["rf_divisor"],
            "checks": checks,
            "passed": all(check["passed"] for check in checks.values()),
        })
    report = {
        "status": "RF refinement only; wake bins, CSR grid/steps and particle sampling are not refined",
        "passed": all(pair["passed"] for pair in comparisons),
        "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
        "rms_limits": LIMITS.tolist(),
        "maximum_limits": (5 * LIMITS).tolist(),
        "beta_relative_limit": BETA_RELATIVE_LIMIT,
        "alpha_absolute_limit": ALPHA_ABSOLUTE_LIMIT,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "pair_passed": [p["passed"] for p in comparisons]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
