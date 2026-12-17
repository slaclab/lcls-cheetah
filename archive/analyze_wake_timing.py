"""Trace wake-only timing and energy residuals using saved full-line particles."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import cheetah
from archive.validate_bc2_bend_restart import BENDS, converted
from archive.validate_end_wake_replays import metrics
from validate_injector import sha256, source_hashes
from validate_lcls import physical


CHECKPOINTS = (
    "CATHODE", "ZLIN00", "L0AWAKE", "LHBEG", "BXH1#2",
    "BC1CEND", "TD11", "BC2CEND", "BEGUNDH", "HXRSTART", "END",
)


def residual_statistics(error):
    if error.ndim != 2 or not np.isfinite(error).all():
        raise ValueError("Expected finite per-exit, per-particle residuals")
    return {
        "rms": np.sqrt(np.mean(error**2, axis=1)),
        "mean": np.mean(error, axis=1),
        "std": np.std(error, axis=1),
        "maximum": np.max(np.abs(error), axis=1),
    }


def first_crossing(points, values, threshold):
    indices = np.flatnonzero(values > threshold)
    if not len(indices):
        return None
    i = int(indices[0])
    return {
        "name": points[i]["name"],
        "index": points[i]["index"],
        "s_m": points[i]["s_m"],
        "rms_m": float(values[i]),
        "previous": (
            {"name": points[i - 1]["name"], "index": points[i - 1]["index"],
             "s_m": points[i - 1]["s_m"], "rms_m": float(values[i - 1])}
            if i else None
        ),
    }


def particle_energy(particles, reference, mass):
    p0c = np.sqrt(reference**2 - mass**2)
    return reference[:, None] + p0c[:, None] * particles[:, :, 5]


def bend_replays(candidate, bend_run, source_report, report_path, particles_path, data, mass):
    config = json.loads((candidate / "conversion.json").read_text())
    model_path = candidate / "cathode_end_candidate.json"
    restart_report_path = bend_run / "report.json"
    restart_report = json.loads(restart_report_path.read_text())
    if sha256(model_path) != source_report["provenance"]["candidate_sha256"]:
        raise ValueError("Candidate does not match the saved full-line comparison")
    if sha256(model_path) != config["provenance"]["model_sha256"] or sha256(model_path) != restart_report["candidate_sha256"]:
        raise ValueError("Candidate does not match the restart control")
    if restart_report["source_report_sha256"] != sha256(report_path) or restart_report["source_particles_sha256"] != sha256(particles_path):
        raise ValueError("Restart control belongs to a different full-line comparison")
    if not restart_report["baseline_passed"]:
        raise ValueError("Bmad restart control did not reproduce the saved baseline")
    if source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source differs from conversion")
    model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    if len(model.elements) != len(config["alignment"]):
        raise ValueError("Candidate alignment does not match its elements")
    results = {}
    for wake, case in (("off", "off"), ("on", "wake")):
        points = source_report["cases"][case]["per_exit"]
        for name, (entry, exit_) in BENDS.items():
            saved_indices = [[i for i, point in enumerate(points) if point["name"] == label] for label in (entry, exit_)]
            model_indices = [
                [i for i, point in enumerate(config["alignment"]) if point is not None and point["name"] == label]
                for label in (entry, exit_)
            ]
            if any(len(indices) != 1 for indices in (*saved_indices, *model_indices)):
                raise ValueError(f"Missing or ambiguous alignment at {name}")
            before, after = (indices[0] for indices in saved_indices)
            model_before, model_after = (indices[0] for indices in model_indices)
            if model_after != model_before + 1:
                raise ValueError(f"Expected one Cheetah element between {entry} and {exit_}")
            element = model.elements[model_after]
            with np.load(bend_run / f"{name}-{wake}.npz", allow_pickle=False) as restarted:
                restart_start, restart_energy = converted(restarted, f"{name}_start", mass)
                bmad_exit, bmad_energy = converted(restarted, f"{name}_end", mass)
                expected_exit = physical(bmad_exit, bmad_energy, mass)
            np.testing.assert_allclose(restart_start, data[f"bmad_{case}"][before], rtol=1e-10, atol=1e-13)
            np.testing.assert_allclose(restart_energy, data[f"bmad_energy_{case}"][before], rtol=1e-12)
            charges = data["charges"]
            values = {}
            for code in ("bmad", "cheetah"):
                entrance = data[f"{code}_{case}"][before]
                energy = float(data[f"{code}_energy_{case}"][before])
                beam = cheetah.ParticleBeam(
                    torch.from_numpy(np.column_stack((entrance, np.ones(len(entrance))))),
                    torch.tensor(energy, dtype=torch.float64),
                    torch.from_numpy(charges.copy()), dtype=torch.float64,
                )
                with torch.no_grad():
                    outgoing = element.track(beam)
                if outgoing.num_particles != len(charges) or not torch.all(outgoing.survival_probabilities == 1):
                    raise ValueError(f"Unexpected particle loss at {name}")
                np.testing.assert_allclose(outgoing.particle_charges.numpy(), charges, rtol=1e-12, atol=0)
                values[code] = physical(outgoing.particles[:, :6].numpy(), outgoing.energy.item(), mass)
            full_exit = physical(data[f"cheetah_{case}"][after], data[f"cheetah_energy_{case}"][after], mass)
            replay_error = np.max(np.abs(values["cheetah"] - full_exit), axis=0)
            if np.any(replay_error > np.array([1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-3])):
                raise ValueError(f"Cheetah bend replay does not reproduce its full-line exit at {name}")
            input_bmad = physical(data[f"bmad_{case}"][before], data[f"bmad_energy_{case}"][before], mass)
            input_cheetah = physical(data[f"cheetah_{case}"][before], data[f"cheetah_energy_{case}"][before], mass)
            bmad_reference = float(data[f"bmad_energy_{case}"][before])
            cheetah_reference = float(data[f"cheetah_energy_{case}"][before])
            bmad_p0 = np.sqrt(bmad_reference**2 - mass**2)
            cheetah_p0 = np.sqrt(cheetah_reference**2 - mass**2)
            common_reference = data[f"cheetah_{case}"][before].copy()
            common_reference[:, [1, 3]] *= cheetah_p0 / bmad_p0
            common_reference[:, 5] = (input_cheetah[:, 5] - bmad_reference) / bmad_p0
            isolated = {}
            for coordinate, label in enumerate(("x", "px", "y", "py", "tau", "energy")):
                hybrid = data[f"bmad_{case}"][before].copy()
                hybrid[:, coordinate] = common_reference[:, coordinate]
                beam = cheetah.ParticleBeam(
                    torch.from_numpy(np.column_stack((hybrid, np.ones(len(hybrid))))),
                    torch.tensor(bmad_reference, dtype=torch.float64),
                    torch.from_numpy(charges.copy()), dtype=torch.float64,
                )
                with torch.no_grad():
                    outgoing = element.track(beam)
                if outgoing.num_particles != len(charges) or not torch.all(outgoing.survival_probabilities == 1):
                    raise ValueError(f"Unexpected particle loss in {name} sensitivity replay")
                np.testing.assert_allclose(outgoing.particle_charges.numpy(), charges, rtol=1e-12, atol=0)
                difference = physical(outgoing.particles[:, :6].numpy(), outgoing.energy.item(), mass) - values["bmad"]
                isolated[label] = {
                    "tau_rms_m": float(np.sqrt(np.mean(difference[:, 4] ** 2))),
                    "tau_mean_m": float(np.mean(difference[:, 4])),
                }
            results[f"{name}_wake_{wake}"] = {
                "entry": entry, "exit": exit_,
                "incoming_cheetah_minus_bmad": metrics(input_cheetah, input_bmad),
                "cheetah_using_bmad_input_minus_restarted_bmad": metrics(values["bmad"], expected_exit),
                "cheetah_using_original_input_minus_restarted_bmad": metrics(values["cheetah"], expected_exit),
                "cheetah_replay_minus_saved_maximum": replay_error.tolist(),
                "isolated_input_coordinate_effect": isolated,
            }
    return {
        "status": (
            "identical six-coordinate entrance replay; restart recreates Bmad hidden state. "
            "Coordinate sensitivities independently replace one Bmad input coordinate with "
            "Cheetah's value, expressed at Bmad's reference momentum; effects need not add."
        ),
        "bmad_restart_report_sha256": sha256(restart_report_path),
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--bend-run", type=Path)
    args = parser.parse_args()
    if (args.candidate is None) != (args.bend_run is None):
        parser.error("--candidate and --bend-run must be provided together")
    report_path = args.run / "report.json"
    particles_path = args.run / "particles.npz"
    source = json.loads(report_path.read_text())
    if source["scope"] != ["CATHODE", "END"]:
        raise ValueError("Expected a complete cathode-to-END comparison")
    points = source["cases"]["wake"]["per_exit"]
    s = np.array([point["s_m"] for point in points])
    if np.any(np.diff(s) < -1e-9):
        raise ValueError("Checkpoint positions are not ordered")
    matches = {name: [i for i, point in enumerate(points) if point["name"] == name] for name in CHECKPOINTS}
    if any(len(indices) != 1 for indices in matches.values()):
        raise ValueError(f"Missing or ambiguous checkpoints: {matches}")
    mass = cheetah.Species("electron", dtype=torch.float64).mass_eV.item()
    residuals = {}
    replays = None
    with np.load(particles_path, allow_pickle=False) as data:
        particles = {}
        energies = {}
        for case in ("off", "wake"):
            for code in ("bmad", "cheetah"):
                key = f"{code}_{case}"
                particles[key] = data[key]
                reference = data[f"{code}_energy_{case}"]
                if particles[key].shape != (len(points), len(data["charges"]), 6) or reference.shape != s.shape:
                    raise ValueError(f"Unexpected saved particle shape for {key}")
                energies[key] = particle_energy(particles[key], reference, mass)
        for coordinate, values in (
            ("tau_m", {key: value[:, :, 4] for key, value in particles.items()}),
            ("energy_eV", energies),
        ):
            residuals[coordinate] = {
                case: residual_statistics(values[f"cheetah_{case}"] - values[f"bmad_{case}"])
                for case in ("off", "wake")
            }
            residuals[coordinate]["wake_signal"] = residual_statistics(
                (values["cheetah_wake"] - values["cheetah_off"])
                - (values["bmad_wake"] - values["bmad_off"])
            )
        if args.bend_run:
            replays = bend_replays(args.candidate, args.bend_run, source, report_path, particles_path, data, mass)
    for coordinate, index in (("tau_m", 4), ("energy_eV", 5)):
        actual = residuals[coordinate]["wake"]["rms"]
        expected = np.array([point["rms"][index] for point in points])
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8 if index == 5 else 1e-16)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_results = {}
    for name, indices in matches.items():
        i = indices[0]
        checkpoint_results[name] = {
            "s_m": float(s[i]),
            **{
                coordinate: {
                    case: {key: float(value[i]) for key, value in statistics.items()}
                    for case, statistics in cases.items()
                }
                for coordinate, cases in residuals.items()
            },
        }
    summary = {
        "status": (
            "saved-particle timing trace and identical-input Cheetah bend replays; "
            "cached-beta control is in the Bmad restart report"
            if replays is not None else
            "postprocessing saved particles; no tracking or cached-beta measurement"
        ),
        "particle_count": int(particles["bmad_wake"].shape[1]),
        "reference": "Cheetah minus Bmad; no recentering or particle reordering",
        "wake_signal": "(Cheetah wake-on - off) - (Bmad wake-on - off)",
        "threshold_crossings": {
            f"{threshold:g}_nm": first_crossing(points, residuals["tau_m"]["wake"]["rms"], threshold * 1e-9)
            for threshold in (1, 10, 100, 500)
        },
        "checkpoints": checkpoint_results,
        "bend_replays": replays,
        "source_report_sha256": sha256(report_path),
        "source_particles_sha256": sha256(particles_path),
        "script_sha256": sha256(Path(__file__)),
    }
    (output / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    bc2 = s[matches["BC2CEND"][0]]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for row, (coordinate, scale, unit) in enumerate((
        ("tau_m", 1e9, "nm"), ("energy_eV", 1e-3, "keV"),
    )):
        for column, end in enumerate((60, bc2)):
            ax = axes[row, column]
            for case, label in (("wake", "Total"), ("wake_signal", "Wake-induced"), ("off", "Collectives off")):
                ax.plot(s, residuals[coordinate][case]["rms"] * scale, label=label, linewidth=1)
            ax.set_xlim(0, end)
            ax.set_yscale("log")
            ax.set_ylabel(f"RMS residual [{unit}]")
            ax.set_xlabel("s [m]")
            ax.grid(True, alpha=0.25)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output / "wake_timing_trace.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"threshold_crossings": summary["threshold_crossings"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
