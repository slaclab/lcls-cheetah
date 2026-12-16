"""Audit, but do not validate or track, the CATHODE-to-TD11 conversion."""

import argparse
import hashlib
import json
import os
import platform
import re
import warnings
from pathlib import Path

import torch

import cheetah


def base_name(name):
    return re.sub(r"(#\d+|_split_\d+|_drift|_aperture)$", "", name.lower())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--tao-lib", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.lcls_root.resolve()
    os.environ["LCLS_LATTICE"] = str(root)
    from pytao import Tao

    init = root / "bmad/models/cu_hxr/tao.init"
    lattice = root / "bmad/models/cu_hxr/cu_hxr.lat.bmad"
    library = args.tao_lib.resolve(strict=True)
    tao = Tao(
        init_file=str(init),
        noplot=True,
        so_lib=str(library),
    )
    reference = [
        tao.ele_head(str(int(index)))
        for index in tao.lat_list("CATHODE:TD11", "ele.ix_ele")
    ]
    if reference[0]["name"] != "CATHODE" or reference[-1]["name"] != "TD11":
        raise ValueError("Tao did not return the requested range")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        segment = cheetah.Segment.from_bmad(
            str(lattice), dtype=torch.float64
        ).flattened().subcell("cathode", "td11")
    position = reference[0]["s"]
    elements = []
    for element in segment.elements:
        position += element.length.item()
        matches = [
            head for head in reference
            if base_name(head["name"]) == base_name(element.name)
            and abs(head["s"] - position) < 1e-8
        ]
        elements.append({
            "name": element.name,
            "type": type(element).__name__,
            "s_m": position,
            "length_m": element.length.item(),
            "source_matches": [
                {"index": h["ix_ele"], "name": h["name"], "type": h["key"], "s_m": h["s"]}
                for h in matches
            ],
        })
    taylor_as_drift = [
        element for element in elements
        if element["type"] == "Drift"
        and any(match["type"] == "Taylor" for match in element["source_matches"])
    ]
    unmatched = [element for element in elements if not element["source_matches"]]
    distance_error = position - reference[-1]["s"]
    issues = bool(abs(distance_error) > 1e-8 or taylor_as_drift or unmatched)
    report = {
        "scope": ["CATHODE", "TD11"],
        "status": "conversion audit only; no tracking or physics validation",
        "passed": not issues,
        "position_tolerance_m": 1e-8,
        "bmad_end_s_m": reference[-1]["s"],
        "cheetah_end_s_m": position,
        "end_difference_m": distance_error,
        "bmad_tracking_element_count": len(reference),
        "cheetah_element_count": len(elements),
        "unmatched_count": len(unmatched),
        "taylor_as_drift_count": len(taylor_as_drift),
        "import_warning_count": len(caught),
        "provenance": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cheetah_path": str(Path(cheetah.__file__).resolve()),
            "tao_library": str(library),
            "tao_library_sha256": sha256(library),
            "init_sha256": sha256(init),
            "lcls_bmad_source_sha256": {
                str(path.relative_to(root / "bmad")): sha256(path)
                for path in sorted((root / "bmad").rglob("*.bmad")) if path.is_file()
            },
            "cheetah_python_source_sha256": {
                str(path.relative_to(Path(cheetah.__file__).parent)): sha256(path)
                for path in sorted(Path(cheetah.__file__).parent.rglob("*.py")) if path.is_file()
            },
            "runner_sha256": sha256(Path(__file__)),
        },
        "elements": elements,
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        key: value for key, value in report.items()
        if key not in ("elements", "provenance")
    }, indent=2))
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
