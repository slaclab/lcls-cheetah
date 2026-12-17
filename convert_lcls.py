"""Build a source-resolved, unvalidated CATHODE-to-TD11 or END candidate."""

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


WALL_WAKE_FILES = {
    "RWWAKE3H": "wakefield_SS_24.5mmR.bmad",
    "RWWAKE4H": "wakefield_Cu_17.4mmR.bmad",
    "RWWAKE5H": "wakefield_Al_5mm_gap_flat.bmad",
}


def base_name(name):
    return re.sub(r"(#\d+|_split_\d+|_drift|_aperture)$", "", name.lower())


def tensor(value):
    return torch.tensor(value, dtype=torch.float64)


def parse_wake_overrides(values):
    overrides = {}
    for value in values:
        name, separator, convention = value.partition("=")
        name = name.upper()
        if not separator or not name or convention not in (
            "bmad", "bmad_20260508", "bmad_20260508_post_midpoint", "bmad_20260508_source"
        ):
            raise ValueError(f"Invalid wake convention override: {value}")
        if name in overrides:
            raise ValueError(f"Duplicate wake convention override: {name}")
        overrides[name] = convention
    return overrides


def source_wake_reference(tao, name, reference):
    """Resolve the source wake owner/piece using binary, not formatted, Tao positions."""
    pieces = [
        head for head in reference
        if base_name(head["name"]).upper() == name and head["key"] == "Lcavity"
    ]
    if not pieces:
        raise ValueError(f"No tracking pieces for cavity {name}")
    owner = tao.ele_gen_attribs(name)
    owner_start = float(tao.evaluate(f"ele::{pieces[0]['ix_ele'] - 1}[s]").item())
    matches = []
    for piece in pieces:
        index = piece["ix_ele"]
        start = float(tao.evaluate(f"ele::{index - 1}[s]").item())
        end = float(tao.evaluate(f"ele::{index}[s]").item())
        length = tao.ele_gen_attribs(str(index))["L"]
        if piece["name"] == name:
            distance = owner["L"] / 2
        else:
            distance = (1.0 - 1e-10) * owner["L"] / 2 + owner_start - start
        if not 0 <= distance < length:
            continue
        slice_position = ((end - length) + distance) - owner_start
        last_slave = piece["name"] != name and piece["ix_ele"] == pieces[-1]["ix_ele"]
        # Bmad's super-slave RF setup assigns the exit reference to a last-slave slice
        position = owner["L"] if last_slave else slice_position
        if not np.isfinite(position) or not 0 <= position <= owner["L"]:
            raise ValueError(f"Invalid source wake reference for {name}: {position}")
        matches.append({
            "owner": name, "piece": piece["name"], "piece_index": index,
            "owner_s_start_m": owner_start, "piece_s_start_m": start,
            "piece_s_end_m": end, "piece_length_m": length, "wake_distance_m": distance,
            "reference_position_m": position,
            "slice_reference_position_m": slice_position,
            "reference_rule": "last_super_slave_exit" if last_slave else "rf_slice_position",
        })
    if len(matches) != 1:
        raise ValueError(f"Expected one source wake reference for {name}, found {matches}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--rf-divisor", type=int, default=1)
    parser.add_argument("--end", choices=("TD11", "END"), default="TD11")
    parser.add_argument("--wake-bins", type=int, default=131072)
    parser.add_argument("--wall-wake-bins", type=int, help="grid size for thin resistive-wall wakes")
    parser.add_argument(
        "--wake-convention", choices=("bmad", "bmad_20260508", "bmad_20260508_source"), default="bmad",
        help="compatibility options reproduce version-specific Bmad normalization; physical bmad remains the default",
    )
    parser.add_argument(
        "--wake-convention-override", action="append", default=[], metavar="CAVITY=CONVENTION",
        help="explicit per-cavity wake convention, including bmad_20260508_post_midpoint; can be repeated",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rf_divisor < 1 or args.wake_bins < 4 or (
        args.wall_wake_bins is not None and args.wall_wake_bins < 4
    ):
        parser.error("RF divisor must be positive and wake bins at least four")
    wall_wake_bins = args.wake_bins if args.wall_wake_bins is None else args.wall_wake_bins
    try:
        overrides = parse_wake_overrides(args.wake_convention_override)
    except ValueError as exc:
        parser.error(str(exc))
    unused_overrides = set(overrides)
    root = args.lcls_root.resolve()
    os.environ["LCLS_LATTICE"] = str(root)
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if "bmad_20260508_source" in (args.wake_convention, *overrides.values()) and package["version"] != "20260508.0":
        raise ValueError("Source wake bookkeeping is verified only for Bmad 20260508.0")
    from pytao import Tao

    tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
    if str(library) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("The requested Tao library is not mapped")
    reference = [
        tao.ele_head(str(int(index)))
        for index in tao.lat_list(f"CATHODE:{args.end}", "ele.ix_ele")
    ]
    if reference[0]["name"] != "CATHODE" or reference[-1]["name"] != args.end:
        raise ValueError(f"Tao did not return CATHODE through {args.end}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        segment = cheetah.Segment.from_bmad(
            str(root / "bmad/models/cu_hxr/cu_hxr.lat.bmad"), dtype=torch.float64
        ).flattened().subcell("cathode", "td11" if args.end == "TD11" else "enddmph_2")
    if args.end == "END":
        if reference[-2]["name"] != "ENDDMPH_2" or reference[-2]["s"] != reference[-1]["s"]:
            raise ValueError("Unexpected synthetic END marker placement")
        segment.elements.append(cheetah.Marker(name="end", dtype=torch.float64))
    corrected = []
    changes = []
    wake_references = {}
    for element in segment.elements:
        name = base_name(element.name).upper()
        if isinstance(element, cheetah.Aperture):
            changes.append({"name": element.name, "reason": "apertures excluded in controlled comparison"})
            continue
        if name in ("D11O", "D11OA", "D21OA", "D21OB") and isinstance(element, cheetah.Drift):
            before = element.length.item()
            element.length = tensor(tao.ele_gen_attribs(name)["L"])
            changes.append({"name": element.name, "reason": "source bunch-compressor overlay", "length_before_m": before, "length_after_m": element.length.item()})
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
            element.length = tensor(attrs["L"])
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
                if element.wake_convention == "bmad_20260508_source":
                    wake_references[name] = source_wake_reference(tao, name, reference)
                    element.wake_reference_position = tensor(wake_references[name]["reference_position_m"])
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
        elif isinstance(element, cheetah.Patch):
            attrs = tao.ele_gen_attribs(name)
            if (
                any(attrs[key] != 0 for key in (
                    "L", "X_OFFSET", "Y_OFFSET", "Z_OFFSET", "X_PITCH", "Y_PITCH",
                    "T_OFFSET", "E_TOT_OFFSET", "E_TOT_SET", "P0C_SET",
                ))
                or attrs["REF_COORDS"] != "Exit_End"
                or attrs["FLEXIBLE"]
                or attrs["UPSTREAM_ELE_DIR"] != 1
                or attrs["DOWNSTREAM_ELE_DIR"] != 1
                or element.tilt.item() != attrs["TILT"]
            ):
                raise ValueError(f"Unsupported patch configuration: {name}")
        elif isinstance(element, cheetah.Marker) and name in WALL_WAKE_FILES:
            head = tao.ele_head(name)
            if not head["has#wake"]:
                raise ValueError(f"Expected wake on source marker {name}")
            wake = tao.ele_wake(name, "base")
            table = tao.ele_wake(name, "sr_long_table")
            if (
                wake["sr%scale_with_length"] or wake["sr%z_scale"] != 1
                or not np.isfinite(wake["sr%amp_scale"]) or wake["sr%amp_scale"] <= 0
                or tao.ele_wake(name, "sr_trans_table") or tao.ele_wake(name, "lr_mode_table")
                or not table or any(row[4] != "none" for row in table)
            ):
                raise ValueError(f"Unsupported marker wake configuration: {name}")
            modes, maximum = wake_modes(
                root / "bmad/wakefields" / WALL_WAKE_FILES[name], scale_with_length=False,
            )
            np.testing.assert_allclose(np.array([row[:4] for row in table]), modes, rtol=1e-8)
            np.testing.assert_allclose(wake["sr%z_max"], maximum, rtol=1e-12)
            modes[:, 0] *= wake["sr%amp_scale"]
            element = cheetah.LongitudinalWake(
                wake_modes=torch.from_numpy(modes),
                wake_num_bins=wall_wake_bins,
                wake_convention="bmad",
                wake_z_max=tensor(maximum),
                name=element.name,
                dtype=torch.float64,
            )
            changes.append({"name": element.name, "reason": "source resistive-wall wake",
                            "amp_scale": wake["sr%amp_scale"], "wake_file": WALL_WAKE_FILES[name]})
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
    for element_index, element in enumerate(corrected):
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
        if head["has#wake"] and not isinstance(element, (cheetah.Cavity, cheetah.LongitudinalWake)):
            raise ValueError(f"Unsupported wake-bearing source element: {head['name']}")
        if head["key"] == "Taylor":
            taylor_count += 1
            corrected[element_index] = convert_map(tao, head["ix_ele"], f"{element.name}_{taylor_count}")
            changes.append({"name": element.name, "index": head["ix_ele"], "reason": "restore source Taylor polynomial"})
        aligned.append({"index": head["ix_ele"], "name": head["name"], "type": head["key"], "s_m": head["s"]})
        spans.append((base_name(element.name), start, position))
        length = element.length.item()
        split_points.append(
            sorted({(h["s"] - start) / length for h in reference if start + 1e-9 < h["s"] < position - 1e-9})
            if length and head["key"] != "Taylor" else []
        )
    if taylor_count != sum(head["key"] == "Taylor" for head in reference) or abs(position - reference[-1]["s"]) > 1e-8:
        raise ValueError("Source Taylor maps or final position were not preserved")
    matched_indices = {item["index"] for item in aligned if item is not None}
    omitted = []
    for head in reference:
        if head["ix_ele"] in matched_indices:
            continue
        if head["has#wake"]:
            raise ValueError(f"Omitted wake-bearing source element: {head['name']}")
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
    model = cheetah.Segment(corrected, name=f"lcls_cathode_{args.end.lower()}_candidate")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / f"cathode_{args.end.lower()}_candidate.json"
    save_cheetah_model(model, str(model_path), info="Unvalidated candidate; see conversion.json")
    report = {
        "status": "UNVALIDATED: RF, wake and CSR agreement and convergence are not established",
        "scope": ["CATHODE", args.end],
        "source_end_s_m": reference[-1]["s"],
        "candidate_end_s_m": position,
        "rf_divisor": args.rf_divisor,
        "wake_bins": args.wake_bins,
        "wall_wake_bins": wall_wake_bins,
        "wake_convention": args.wake_convention,
        "wake_convention_overrides": overrides,
        "wake_source_references": wake_references,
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
