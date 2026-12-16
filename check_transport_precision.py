"""Check transport-only residuals against a stringent floating-point budget."""

import argparse
import json
from pathlib import Path

import numpy as np

# These are independent absolute/relative roundoff budgets, not collective limits.
COORD_LIMITS = np.array([1e-12, 1e-13, 1e-12, 1e-13, 1e-12])
ENERGY_RELATIVE_LIMIT = 5e-13
ENERGY_ABSOLUTE_FLOOR_EV = 1e-8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run / "report.json").read_text())
    data = np.load(args.run / "particles.npz", allow_pickle=False)
    if "off" not in report["cases"]:
        raise ValueError("No transport-only case in the selected run")
    points = report["cases"]["off"]["per_exit"]
    bmad_energy = data["bmad_energy_off"]
    cheetah_energy = data["cheetah_energy_off"]
    if len(points) != len(bmad_energy) or len(points) != len(cheetah_energy):
        raise ValueError("Checkpoint energy metadata does not match the report")
    checks = []
    for index, point in enumerate(points):
        limits = np.concatenate((
            COORD_LIMITS,
            [ENERGY_ABSOLUTE_FLOOR_EV + ENERGY_RELATIVE_LIMIT * max(
                abs(bmad_energy[index]), abs(cheetah_energy[index])
            )],
        ))
        rms = np.array(point["rms"])
        maximum = np.array(point["maximum"])
        if not (np.isfinite(rms).all() and np.isfinite(maximum).all()):
            raise ValueError(f"Nonfinite errors at {point['name']}")
        checks.append({
            "index": point["index"],
            "name": point["name"],
            "s_m": point["s_m"],
            "rms": rms.tolist(),
            "maximum": maximum.tolist(),
            "rms_limits": limits.tolist(),
            "passed": bool(np.all(rms <= limits) and np.all(maximum <= 5 * limits)),
        })
    failed = [point for point in checks if not point["passed"]]
    output = {
        "scope": report["scope"],
        "status": "transport-only precision criterion; not an RF-convergence certification",
        "passed": not failed,
        "coordinate_units": report["coordinate_units"],
        "coordinate_rms_absolute_limits": COORD_LIMITS.tolist(),
        "energy_rms_relative_limit": ENERGY_RELATIVE_LIMIT,
        "energy_rms_absolute_floor_eV": ENERGY_ABSOLUTE_FLOOR_EV,
        "maximum_error_multiplier": 5,
        "first_failure": failed[0] if failed else None,
        "end": checks[-1],
        "source_report": str(args.run / "report.json"),
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "passed": output["passed"],
        "first_failure": output["first_failure"],
        "end": output["end"],
    }, indent=2))
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
