"""Build a source-resolved, unvalidated CATHODE-to-TD11 Cheetah candidate."""

import argparse
import json
import os
import re
import warnings
from pathlib import Path

import numpy as np
import torch

import cheetah
from cheetah.latticejson import save_cheetah_model
from validate_injector import sha256, source_hashes, verify_bmad_libraries
from validate_l0a import wake_modes
from validate_taylor import convert_map


def base_name(name):
    return re.sub(r"(#\d+|_split_\d+|_drift|_aperture)$", "", name.lower())


def tensor(value):
    return torch.tensor(value, dtype=torch.float64)


def parse_wake_overrides(values):
    overrides = {}
    for value in values:
        name, separator, convention = value.partition("=")
        name = name.upper()
        if not separator or not name or convention not in ("bmad", "bmad_20260508"):
            raise ValueError(f"Invalid wake convention override: {value}")
        if name in overrides:
            raise ValueError(f"Duplicate wake convention override: {name}")
        overrides[name] = convention
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--rf-divisor", type=int, default=1)
    parser.add_argument("--wake-bins", type=int, default=131072)
    parser.add_argument(
        "--wake-convention", choices=("bmad", "bmad_20260508"), default="bmad",
        help="use bmad_20260508 only to reproduce the observed Bmad wake normalization",
    )
    parser.add_argument(
        "--wake-convention-override", action="append", default=[], metavar="CAVITY=CONVENTION",
        help="explicit per-cavity wake convention; can be repeated",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rf_divisor < 1 or args.wake_bins < 4:
        parser.error("RF divisor must be positive and wake bins at least four")
    try:
        overrides = parse_wake_overrides(args.wake_convention_override)
    except ValueError as exc:
        parser.error(str(exc))
    unused_overrides = set(overrides)
    root = args.lcls_root.resolve()
    os.environ["LCLS_LATTICE"] = str(root)
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    from pytao import Tao

    tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
    if str(library) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("The requested Tao library is not mapped")
    reference = [
        tao.ele_head(str(int(index)))
        for index in tao.lat_list("CATHODE:TD11", "ele.ix_ele")
    ]
    if reference[0]["name"] != "CATHODE" or reference[-1]["name"] != "TD11":
        raise ValueError("Tao did not return CATHODE through TD11")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        segment = cheetah.Segment.from_bmad(
            str(root / "bmad/models/cu_hxr/cu_hxr.lat.bmad"), dtype=torch.float64
        ).flattened().subcell("cathode", "td11")
    corrected = []
    changes = []
    for element in segment.elements:
        name = base_name(element.name).upper()
        if isinstance(element, cheetah.Aperture):
            changes.append({"name": element.name, "reason": "apertures excluded in controlled comparison"})
            continue
        if name in ("D11O", "D11OA") and isinstance(element, cheetah.Drift):
            before = element.length.item()
            element.length = tensor(tao.ele_gen_attribs(name)["L"])
            changes.append({"name": element.name, "reason": "source BC1 overlay", "length_before_m": before, "length_after_m": element.length.item()})
        if isinstance(element, cheetah.Dipole):
            attrs = tao.ele_gen_attribs(name)
            if attrs["FRINGE_TYPE"] != "Full" or attrs["FRINGE_AT"] != "Both_Ends" or attrs["K1"] != 0:
                raise ValueError(f"Unsupported bend configuration: {name}")
            before = {"length": element.length.item(), "angle": element.angle.item()}
            for field, attr in (
                ("length", "L"), ("angle", "ANGLE"), ("dipole_e1", "E1"),
                ("dipole_e2", "E2"), ("fringe_integral", "FINT"),
                ("fringe_integral_exit", "FINTX"),
            ):
                setattr(element, field, tensor(attrs[attr]))
            element.gap = tensor(2 * attrs["HGAP"])
            element.gap_exit = tensor(2 * attrs["HGAPX"])
            element.fringe_type = "full"
            element.tracking_method = "drift_kick_drift"
            changes.append({"name": element.name, "reason": "source bend, overlay and full fringe", "before": before, "after": {"length": element.length.item(), "angle": element.angle.item()}})
        elif isinstance(element, cheetah.Cavity):
            attrs = tao.ele_gen_attribs(name)
            if attrs["CAVITY_TYPE"] != "Traveling_Wave" or attrs["FRINGE_TYPE"] != "Full" or attrs["FRINGE_AT"] != "Both_Ends":
                raise ValueError(f"Unsupported cavity configuration: {name}")
            before = {"voltage": element.voltage.item(), "phase": element.phase.item()}
            element.voltage = tensor(attrs["VOLTAGE"])
            element.phase = tensor(-360 * attrs["PHI0"])
            element.frequency = tensor(attrs["RF_FREQUENCY"])
            element.active_length = tensor(attrs["L_ACTIVE"])
            element.cavity_type = "traveling_wave"
            element.tracking_method = "drift_kick_drift"
            element.num_steps = max(2, int(attrs["N_RF_STEPS"]) // args.rf_divisor)
            head = tao.ele_head(name)
            if head["has#wake"]:
                band = "xband" if name.startswith("L1X") else "sband"
                modes, maximum = wake_modes(root / f"bmad/wakefields/longitudinal_wakes_{band}.bmad")
                wake = tao.ele_wake(name, "base")
                table = tao.ele_wake(name, "sr_long_table")
                if (
                    not wake["sr%scale_with_length"] or wake["sr%amp_scale"] != 1
                    or wake["sr%z_scale"] != 1 or tao.ele_wake(name, "sr_trans_table")
                    or tao.ele_wake(name, "lr_mode_table")
                    or any(row[4] != "none" for row in table)
                ):
                    raise ValueError(f"Unsupported wake configuration: {name}")
                np.testing.assert_allclose(np.array([row[:4] for row in table]), modes, rtol=1e-8)
                np.testing.assert_allclose(wake["sr%z_max"], maximum, rtol=1e-12)
                element.wake_modes = torch.from_numpy(modes)
                element.wake_z_max = tensor(maximum)
                element.wake_scale_with_length = True
                element.wake_convention = overrides.get(name, args.wake_convention)
                unused_overrides.discard(name)
                element.wake_num_bins = args.wake_bins
                element.wake = True
            changes.append({"name": element.name, "reason": "source RF overlays and wake", "before": before, "after": {"voltage": element.voltage.item(), "phase": element.phase.item(), "rf_steps": element.num_steps, "wake": element.wake, "wake_convention": element.wake_convention if element.wake else None}})
        elif isinstance(element, (cheetah.Drift, cheetah.Quadrupole, cheetah.Solenoid)):
            element.tracking_method = "drift_kick_drift"
        elif isinstance(element, cheetah.TransverseDeflectingCavity):
            if element.is_active:
                raise ValueError(f"Active transverse cavity unsupported: {name}")
            changes.append({"name": element.name, "reason": "inactive transverse cavity treated as drift; not validated when powered"})
            element = cheetah.Drift(length=element.length, tracking_method="drift_kick_drift", name=element.name, dtype=torch.float64)
        elif not isinstance(element, (cheetah.Marker, cheetah.Multipole, cheetah.HorizontalCorrector, cheetah.VerticalCorrector)):
            raise ValueError(f"Unsupported element {element.name}: {type(element).__name__}")
        corrected.append(element)

    if unused_overrides:
        raise ValueError(f"Wake overrides did not match enabled source cavities: {sorted(unused_overrides)}")
    aligned = []
    split_points = []
    spans = []
    position = reference[0]["s"]
    taylor_count = 0
    for element in corrected:
        start = position
        position += element.length.item()
        matches = [
            h for h in reference
            if base_name(h["name"]) == base_name(element.name)
            and abs(h["s"] - position) < 1e-8
        ]
        if not matches:
            if element.name.endswith("_svy") and element.length.item() == 0:
                aligned.append(None)
                split_points.append([])
                continue
            raise ValueError(f"No source exit for {element.name} at s={position:.12g}")
        if len(matches) != 1:
            raise ValueError(f"Ambiguous source exit for {element.name} at s={position:.12g}")
        head = matches[0]
        if head["key"] == "Taylor":
            taylor_count += 1
            index = corrected.index(element)
            corrected[index] = convert_map(tao, head["ix_ele"], f"{element.name}_{taylor_count}")
            changes.append({"name": element.name, "index": head["ix_ele"], "reason": "restore source Taylor polynomial"})
        aligned.append({"index": head["ix_ele"], "name": head["name"], "type": head["key"], "s_m": head["s"]})
        spans.append((base_name(element.name), start, position))
        length = element.length.item()
        split_points.append(
            sorted({(h["s"] - start) / length for h in reference if start + 1e-9 < h["s"] < position - 1e-9})
            if length and head["key"] != "Taylor" else []
        )
    if taylor_count != 2 or abs(position - reference[-1]["s"]) > 1e-8:
        raise ValueError("Source Taylor maps or final position were not preserved")
    matched_indices = {item["index"] for item in aligned if item is not None}
    omitted = []
    for head in reference:
        if head["ix_ele"] in matched_indices:
            continue
        attrs = tao.ele_gen_attribs(str(head["ix_ele"]))
        length = head["s"] - head["s_start"]
        covered = any(
            base_name(head["name"]) == name
            and head["s_start"] >= start - 1e-8 and head["s"] <= end + 1e-8
            for name, start, end in spans
        )
        if length > 1e-9 and not covered:
            raise ValueError(f"Uncovered finite source element: {head['name']}")
        if length <= 1e-9 and head["key"] not in ("Marker", "Fixer"):
            if head["key"] not in ("Solenoid", "HKicker", "VKicker"):
                raise ValueError(f"Unsupported omitted source element: {head['name']}")
            if any(attrs.get(key, 0) != 0 for key in ("KS", "KICK", "HKICK", "VKICK")):
                raise ValueError(f"Nonzero omitted source element: {head['name']}")
        omitted.append({"name": head["name"], "index": head["ix_ele"], "type": head["key"], "covered": covered})
    model = cheetah.Segment(corrected, name="lcls_cathode_td11_candidate")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / "cathode_td11_candidate.json"
    save_cheetah_model(model, str(model_path), info="Unvalidated candidate; see conversion.json")
    report = {
        "status": "UNVALIDATED: RF, wake and CSR agreement and convergence are not established",
        "scope": ["CATHODE", "TD11"],
        "source_end_s_m": reference[-1]["s"],
        "candidate_end_s_m": position,
        "rf_divisor": args.rf_divisor,
        "wake_bins": args.wake_bins,
        "wake_convention": args.wake_convention,
        "wake_convention_overrides": overrides,
        "warning_count": len(caught),
        "changes": changes,
        "alignment": aligned,
        "omitted_source_elements": omitted,
        "csr_split_points": split_points,
        "provenance": {
            "bmad_version": package["version"],
            "bmad_build": package["build"],
            "tao_library": str(library),
            "bmad_package_shared_library_sha256": library_hashes,
            "cheetah_path": str(Path(cheetah.__file__).resolve()),
            "cheetah_python_source_sha256": source_hashes(Path(cheetah.__file__).parent, "*.py"),
            "lcls_bmad_source_sha256": source_hashes(root / "bmad", "*.bmad"),
            "model_sha256": sha256(model_path),
            "runner_sha256": sha256(Path(__file__)),
        },
    }
    (output / "conversion.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "elements": len(corrected), "taylor_maps": taylor_count, "endpoint_error_m": position - reference[-1]["s"]}, indent=2))


if __name__ == "__main__":
    main()
