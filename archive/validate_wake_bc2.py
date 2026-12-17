"""Compare a limited wake-convention candidate through BC2 against saved Bmad."""

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import cheetah
from convert_lcls import parse_wake_overrides
from archive.validate_end_wake_replays import metrics
from validate_injector import plot_phase_space, sha256, source_hashes
from validate_lcls import error_metrics, physical


CHECKPOINTS = ("TD11", "K21_3D", "K21_4B", "K22_1A", "D21OA", "BX22#2", "BX23#2", "BC2CEND", "D21W")


def verify_overrides(original, trial, overrides):
    expected = copy.deepcopy(original)
    if not overrides:
        raise ValueError("At least one explicit wake override is required")
    for name, convention in overrides.items():
        key = name.lower()
        if key not in expected["elements"] or expected["elements"][key][0] != "Cavity":
            raise ValueError(f"Missing cavity {name}")
        attributes = expected["elements"][key][1]
        if attributes["wake_convention"] == convention:
            raise ValueError(f"Override for {name} does not change the original model")
        attributes["wake_convention"] = convention
    if expected != trial:
        raise ValueError("Trial model differs from the original beyond the declared wake overrides")


def verify_source_references(original, trial, references):
    expected = copy.deepcopy(original)
    if not references:
        raise ValueError("Source wake references are required")
    for name, reference in references.items():
        kind, attributes = expected["elements"][name.lower()]
        if kind != "Cavity" or not attributes["wake"] or reference["owner"] != name:
            raise ValueError(f"Invalid source wake reference for {name}")
        attributes["wake_convention"] = "bmad_20260508_source"
        attributes["wake_reference_position"] = reference["reference_position_m"]
    for kind, attributes in expected["elements"].values():
        if kind == "Cavity" and "wake_reference_position" not in attributes:
            attributes["wake_reference_position"] = None
    if expected != trial:
        raise ValueError("Trial model differs beyond source wake conventions and reference metadata")


def track(model, beam, end_index, aligned, wake_on):
    for element in model.elements:
        if isinstance(element, cheetah.Cavity):
            element.wake = wake_on and element.wake_modes is not None
        elif isinstance(element, cheetah.LongitudinalWake):
            element.wake = wake_on
    segment = cheetah.Segment(model.elements[:end_index + 1])
    values, energies = [], []
    with torch.no_grad():
        iterator = segment.beam_along_segment_generator(beam)
        next(iterator)
        for index, outgoing in enumerate(iterator):
            if aligned[index] is None:
                continue
            if outgoing.num_particles != beam.num_particles or not torch.all(outgoing.survival_probabilities == 1):
                raise ValueError(f"Unexpected particle loss at {aligned[index]}")
            np.testing.assert_allclose(outgoing.particle_charges.numpy(), beam.particle_charges.numpy(), rtol=1e-12, atol=0)
            values.append(outgoing.particles[:, :6].numpy().copy())
            energies.append(outgoing.energy.item())
    return np.stack(values), np.array(energies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    changes = parser.add_mutually_exclusive_group(required=True)
    changes.add_argument("--override", action="append", metavar="CAVITY=CONVENTION")
    changes.add_argument("--source-references", action="store_true", help="verify source-derived normalization changes only")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    overrides = parse_wake_overrides(args.override) if args.override else {}
    original_model_path = args.original / "cathode_end_candidate.json"
    trial_model_path = args.trial / "cathode_end_candidate.json"
    original_config = json.loads((args.original / "conversion.json").read_text())
    trial_config = json.loads((args.trial / "conversion.json").read_text())
    report_path = args.run / "report.json"
    source = json.loads(report_path.read_text())
    if source["scope"] != ["CATHODE", "END"] or original_config["scope"] != source["scope"] or trial_config["scope"] != source["scope"]:
        raise ValueError("Expected END candidates and completed END comparison")
    if sha256(original_model_path) != source["provenance"]["candidate_sha256"] or sha256(original_model_path) != original_config["provenance"]["model_sha256"]:
        raise ValueError("Original model does not match the saved comparison")
    if sha256(trial_model_path) != trial_config["provenance"]["model_sha256"]:
        raise ValueError("Trial model hash does not match its conversion")
    if sha256(args.input) != source["provenance"]["input_sha256"]:
        raise ValueError("Input does not match the saved comparison")
    if original_config["alignment"] != trial_config["alignment"] or original_config["csr_split_points"] != trial_config["csr_split_points"]:
        raise ValueError("Trial source alignment or CSR split points differ")
    for config in (original_config, trial_config):
        if source_hashes(args.lcls_root.resolve() / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]:
            raise ValueError("LCLS source differs from conversion")
    current_source = source_hashes(Path(cheetah.__file__).parent, "*.py")
    if current_source != trial_config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source differs from trial conversion")
    if original_config["provenance"]["cheetah_python_source_sha256"] != source["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Original Cheetah source does not match the saved comparison")
    old_source = original_config["provenance"]["cheetah_python_source_sha256"]
    source_changes = sorted(key for key in old_source.keys() | current_source.keys() if old_source.get(key) != current_source.get(key))
    if source_changes and (not args.source_references or source_changes != ["accelerator/cavity.py"]):
        raise ValueError(f"Unexpected Cheetah source changes: {source_changes}")
    original_json, trial_json = json.loads(original_model_path.read_text()), json.loads(trial_model_path.read_text())
    if args.source_references:
        verify_source_references(original_json, trial_json, trial_config["wake_source_references"])
    else:
        verify_overrides(original_json, trial_json, overrides)
    aligned = original_config["alignment"]
    ends = [i for i, point in enumerate(aligned) if point is not None and point["name"] == "D21W"]
    if len(ends) != 1:
        raise ValueError("Missing or ambiguous D21W checkpoint")
    end_index = ends[0]
    points = [point for point in aligned[:end_index + 1] if point is not None]
    saved_points = source["cases"]["wake"]["per_exit"][:len(points)]
    if any(point["index"] != saved["index"] or point["name"] != saved["name"] for point, saved in zip(points, saved_points)) or len(points) != len(saved_points):
        raise ValueError("Saved source checkpoint alignment differs")
    matches = {name: [i for i, point in enumerate(points) if point["name"] == name] for name in CHECKPOINTS}
    if any(len(indices) != 1 for indices in matches.values()):
        raise ValueError(f"Missing or ambiguous checkpoints: {matches}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with np.load(args.input, allow_pickle=False) as data, np.load(args.run / "particles.npz", allow_pickle=False) as saved:
        particles, charges = data["input"], data["charge"]
        np.testing.assert_array_equal(particles, saved["input"])
        np.testing.assert_array_equal(charges, saved["charges"])
        energy = float(saved["bmad_energy_off"][0])
        beam = cheetah.ParticleBeam(
            torch.from_numpy(particles.copy()), torch.tensor(energy, dtype=torch.float64),
            torch.from_numpy(charges.copy()), dtype=torch.float64,
        )
        mass = beam.species.mass_eV.item()
        original_model = cheetah.Segment.from_lattice_json(str(original_model_path), dtype=torch.float64)
        trial_model = cheetah.Segment.from_lattice_json(str(trial_model_path), dtype=torch.float64)
        arrays = {}
        for label, model, wake in (("original_wake", original_model, True), ("trial_off", trial_model, False), ("trial_wake", trial_model, True)):
            print(f"Tracking {label}: CATHODE to D21W", flush=True)
            arrays[label], arrays[f"{label}_energy"] = track(model, beam, end_index, aligned, wake)
            np.savez_compressed(output / f"{label}.npz", particles=arrays[label], energy=arrays[f"{label}_energy"])
        baseline_checks = {}
        for label, saved_case in (("original_wake", "wake"), ("trial_off", "off")):
            actual = physical(arrays[label], arrays[f"{label}_energy"][:, None], mass)
            expected = physical(saved[f"cheetah_{saved_case}"][:len(points)], saved[f"cheetah_energy_{saved_case}"][:len(points), None], mass)
            maximum = np.max(np.abs(actual - expected), axis=(0, 1))
            baseline_checks[label] = {
                "maximum": maximum.tolist(),
                "passed": bool(np.all(maximum <= np.array([1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-3]))),
            }
        bmad_wake = physical(saved["bmad_wake"][:len(points)], saved["bmad_energy_wake"][:len(points), None], mass)
        bmad_off = physical(saved["bmad_off"][:len(points)], saved["bmad_energy_off"][:len(points), None], mass)
        trial_off = physical(arrays["trial_off"], arrays["trial_off_energy"][:, None], mass)
        comparisons, rms_series = {}, {}
        for label in ("original_wake", "trial_wake"):
            actual = physical(arrays[label], arrays[f"{label}_energy"][:, None], mass)
            rms, maximum, passed = error_metrics(actual, bmad_wake)
            rms_series[label] = rms
            signal_rms, signal_maximum, signal_passed = error_metrics((actual - trial_off), (bmad_wake - bmad_off))
            comparisons[label] = {
                name: {
                    "total": {"rms": rms[i].tolist(), "maximum": maximum[i].tolist(), "passed": bool(passed[i])},
                    "wake_signal": {"rms": signal_rms[i].tolist(), "maximum": signal_maximum[i].tolist(), "passed": bool(signal_passed[i])},
                }
                for name, indices in matches.items() for i in indices
            }
        for name in ("BX22#2", "BC2CEND"):
            i = matches[name][0]
            plot_phase_space(output / f"phase_space_trial_wake_{name.replace('#', '_')}.png", saved["bmad_wake"][i], arrays["trial_wake"][i])
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    s = np.array([point["s_m"] for point in points])
    for label, title in (("original_wake", "Original"), ("trial_wake", "Limited trial")):
        axes[0].plot(s, rms_series[label][:, 5] / 1e3, label=title)
        axes[1].plot(s, rms_series[label][:, 4] * 1e9, label=title)
    axes[0].set_ylabel("Energy RMS residual [keV]")
    axes[1].set_ylabel("Tau RMS residual [nm]")
    axes[1].set_xlabel("s [m]")
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "wake_bc2_residuals.png", dpi=150)
    plt.close(fig)
    result = {
        "status": "controlled wake-only trial to D21W; Bmad particles reused from saved END run",
        "scope": ["CATHODE", "D21W"],
        "overrides": overrides,
        "source_reference_count": len(trial_config["wake_source_references"]) if args.source_references else 0,
        "cheetah_source_changes": source_changes,
        "cheetah_python_source_sha256": current_source,
        "coordinate_units": ["m", "dimensionless", "m", "dimensionless", "m", "eV"],
        "baseline_limits": [1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-3],
        "baseline_reproduction": baseline_checks,
        "comparisons": comparisons,
        "original_candidate_sha256": sha256(original_model_path),
        "trial_candidate_sha256": sha256(trial_model_path),
        "input_sha256": sha256(args.input),
        "source_report_sha256": sha256(report_path),
        "source_particles_sha256": sha256(args.run / "particles.npz"),
        "script_sha256": sha256(Path(__file__)),
    }
    result["passed"] = all(check["passed"] for check in baseline_checks.values()) and all(
        entry["total"]["passed"] and entry["wake_signal"]["passed"]
        for entry in comparisons["trial_wake"].values()
    )
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "baseline_reproduction": baseline_checks, "comparisons": comparisons}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
