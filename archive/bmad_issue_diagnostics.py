"""Reproduce Bmad wake normalization and bend restart observations."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

import cheetah
from cheetah.utils.bmadx import bmad_to_cheetah_coords
from validate_injector import SWITCHES, sha256, source_hashes, verify_bmad_libraries
from validate_l0a import wake_modes


def configure_beam(tao, input_path, start, end):
    for command in (
        "set global lattice_calc_on = F",
        f"set beam_init position_file = {input_path}",
        "set beam_init n_particle = 128",
        "set beam_init n_bunch = 1",
        f"set beam_init track_start = {start}",
        f"set beam_init track_end = {end}",
        "set beam saved_at = *",
        "set beam always_reinit = F",
    ):
        tao.cmd(command)
    for switch in SWITCHES:
        tao.cmd(f"set bmad_com {switch} = F")


def snapshot(tao, point):
    fields = ("x", "px", "y", "py", "z", "pz", "p0c", "t", "charge", "state")
    values = {key: tao.bunch1(point, key) for key in fields}
    if len(values["state"]) != 128 or not np.all(values["state"] == 1):
        raise ValueError(f"Particle loss or unexpected bunch size at {point}")
    return values


def write_bunch(path, values):
    np.testing.assert_array_equal(values["p0c"], values["p0c"][0])
    coords = np.stack([values[key] for key in ("x", "px", "y", "py", "z", "pz")], axis=-1)
    np.savetxt(
        path, coords, fmt="%.17g",
        header=(
            f"species = electron\np0c = {values['p0c'][0]:.17g}\nstate = alive\n"
            f"charge_tot = {values['charge'].sum():.17g}\n! x px y py z pz"
        ),
        comments="#",
    )


def worker(args, library):
    from pytao import Tao

    os.environ["LCLS_LATTICE"] = str(args.lcls_root)
    parts = args.worker.split("-")
    if parts[0] == "bend":
        _, wake, mode = parts
        tao = Tao(
            init_file=str(args.lcls_root / "bmad/models/cu_hxr/tao.init"),
            noplot=True, so_lib=str(library),
        )
        input_path = args.input if mode == "full" else args.output / f"bend-{wake}-input.bmad"
        configure_beam(tao, input_path, "CATHODE" if mode == "full" else "LHBEG", "BXH1#2")
        tao.cmd(f"set bmad_com sr_wakes_on = {'T' if wake == 'on' else 'F'}")
        tao.track_beam(use_progress_bar=False)
        start, end = snapshot(tao, "LHBEG"), snapshot(tao, "BXH1#2")
        tao.cmd(f"write beam -hdf5 -at LHBEG {args.output / (args.worker + '-LHBEG.h5')}")
        if mode == "full":
            write_bunch(args.output / f"bend-{wake}-input.bmad", start)
        values = {f"{name}_{key}": value for name, point in (("start", start), ("end", end)) for key, value in point.items()}
        values["bend_length"] = tao.ele_gen_attribs("BXH1")["L"]
    elif parts[0] == "k21":
        mode = parts[1]
        tao = Tao(
            init_file=str(args.lcls_root / "bmad/models/cu_hxr/tao.init"),
            noplot=True, so_lib=str(library),
        )
        starts = {"b": "BEGL1", "c": "DAQA2", "d": "DAQA4"}
        ends = {"b": "K21_1B#2", "c": "K21_1C#2", "d": "K21_1D#4"}
        if mode == "input":
            configure_beam(tao, args.input, "CATHODE", "DAQA4")
            tao.cmd("set bmad_com sr_wakes_on = T")
            tao.track_beam(use_progress_bar=False)
            values = {}
            for name, start in starts.items():
                point = snapshot(tao, start)
                write_bunch(args.output / f"k21-{name}-input.bmad", point)
                values.update({f"{name}_{key}": value for key, value in point.items()})
        else:
            _, name, wake = parts
            configure_beam(tao, args.output / f"k21-{name}-input.bmad", starts[name], ends[name])
            tao.cmd(f"set bmad_com sr_wakes_on = {'T' if wake == 'on' else 'F'}")
            tao.track_beam(use_progress_bar=False)
            start, end = (snapshot(tao, point) for point in (starts[name], ends[name]))
            values = {f"{point_name}_{key}": value for point_name, point in (("start", start), ("end", end)) for key, value in point.items()}
    else:
        _, voltage, wake = parts
        voltage_value = {"zero": 0.0, "20mv": 20e6, "58mv": 58010690.667105}[voltage]
        wake_file = args.lcls_root / "bmad/wakefields/longitudinal_wakes_sband.bmad"
        lattice = args.output / f"wake-{voltage}.lat.bmad"
        lattice.write_text(
            "parameter[geometry] = open\n"
            "parameter[particle] = electron\n"
            "beginning[e_tot] = 6000000\n"
            "beginning[beta_a] = 1\nbeginning[beta_b] = 1\n"
            "START: marker\n"
            f"CAV: lcavity, l = 3.095244, voltage = {voltage_value:.17g}, "
            "phi0 = -0.003055555555555556, rf_frequency = 2856000000, "
            "cavity_type = traveling_wave, n_rf_steps = 256\n"
            f"CAV[sr_wake] = call::{wake_file}\n"
            "ENDPOINT: marker\n"
            "LAT: line = (START, CAV, ENDPOINT)\n"
            "MID: marker, superimpose, ref = CAV, ref_origin = beginning, offset = 1.547622\n"
            "use, LAT\n"
        )
        tao = Tao(lattice_file=str(lattice), noplot=True, nostartup=True, so_lib=str(library))
        configure_beam(tao, args.input, "START", "ENDPOINT")
        tao.cmd(f"set bmad_com sr_wakes_on = {'T' if wake == 'on' else 'F'}")
        tao.track_beam(use_progress_bar=False)
        mid, end = snapshot(tao, "MID"), snapshot(tao, "ENDPOINT")
        values = {f"{name}_{key}": value for name, point in (("mid", mid), ("end", end)) for key, value in point.items()}
    np.savez_compressed(args.output / f"{args.worker}.npz", **values)
    print(f"{args.worker}: completed", flush=True)


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def cached_beta(path, z):
    with h5py.File(path) as output:
        time = output["data/00001/particles/electron/time"][:]
    if time.shape != z.shape or np.any(time == 0) or not np.isfinite(time).all():
        raise ValueError(f"Cannot derive cached beta from {path}")
    return -z / (299792458.0 * time)


def k21_control(args, model, name, mass):
    with np.load(args.output / f"k21-{name}-on.npz") as on, np.load(args.output / f"k21-{name}-off.npz") as off:
        for key in ("x", "px", "y", "py", "z", "pz", "p0c", "charge"):
            np.testing.assert_array_equal(on[f"start_{key}"], off[f"start_{key}"])
        coords = np.stack([on[f"start_{key}"] for key in ("x", "px", "y", "py", "z", "pz")], axis=-1)
        particles, energy = bmad_to_cheetah_coords(
            torch.from_numpy(coords), torch.tensor(on["start_p0c"][0], dtype=torch.float64),
            torch.tensor(mass, dtype=torch.float64),
        )
        beam = cheetah.ParticleBeam(particles, energy, torch.from_numpy(on["start_charge"]))
        cavities = [element for element in model.elements if element.name == f"k21_1{name}"]
        if len(cavities) != 1 or not isinstance(cavities[0], cheetah.Cavity) or not cavities[0].wake:
            raise ValueError(f"Candidate must contain one wake-enabled K21_1{name.upper()} cavity")
        cavity = cavities[0]
        pc_on = on["end_p0c"] * (1 + on["end_pz"])
        pc_off = off["end_p0c"] * (1 + off["end_pz"])
        bmad_signal = np.hypot(pc_on, mass) - np.hypot(pc_off, mass)
        control = {
            "bmad_exit_signal_rms_eV": rms(bmad_signal),
            "candidate_sha256": sha256(args.candidate),
            "wake_conventions": {},
        }
        with torch.no_grad():
            cavity.wake = False
            no_wake = cavity.track(beam)
            p0 = (no_wake.energy.square() - mass**2).sqrt()
            energy_off = (no_wake.energy + p0 * no_wake.p).numpy()
            cavity.wake = True
            for convention in ("bmad", "bmad_20260508"):
                cavity.wake_convention = convention
                tracked = cavity.track(beam)
                p0 = (tracked.energy.square() - mass**2).sqrt()
                signal = (tracked.energy + p0 * tracked.p).numpy() - energy_off
                control["wake_conventions"][convention] = {
                    "signal_rms_eV": rms(signal),
                    "signal_residual_rms_eV": rms(signal - bmad_signal),
                }
    return control


def summarize(args, package, library_hashes):
    results = {}
    mass = cheetah.Species("electron", dtype=torch.float64).mass_eV.item()
    for wake in ("off", "on"):
        with np.load(args.output / f"bend-{wake}-full.npz") as full, np.load(args.output / f"bend-{wake}-restart.npz") as restarted:
            for name in ("start", "end"):
                np.testing.assert_allclose(full[f"{name}_charge"], restarted[f"{name}_charge"], rtol=1e-12, atol=0)
            results[f"bend_wake_{wake}"] = {
                name: {
                    key: {"rms": rms(full[f"{name}_{key}"] - restarted[f"{name}_{key}"]),
                          "maximum": float(np.max(np.abs(full[f"{name}_{key}"] - restarted[f"{name}_{key}"])))}
                    for key in ("x", "px", "y", "py", "z", "pz", "p0c", "t")
                }
                for name in ("start", "end")
            }
            beta_full = cached_beta(args.output / f"bend-{wake}-full-LHBEG.h5", full["start_z"])
            beta_restart = cached_beta(args.output / f"bend-{wake}-restart-LHBEG.h5", restarted["start_z"])
            momentum = full["start_p0c"] * (1 + full["start_pz"])
            beta_momentum = momentum / np.hypot(momentum, mass)
            p0 = full["start_p0c"][0]
            beta_ref = p0 / np.hypot(p0, mass)
            length = float(full["bend_length"])
            np.testing.assert_equal(length, restarted["bend_length"])
            predicted = length * (beta_full - beta_restart) / beta_ref
            observed = full["end_z"] - restarted["end_z"]
            results[f"bend_wake_{wake}"]["cached_beta_control"] = {
                "full_minus_momentum_beta_rms": rms(beta_full - beta_momentum),
                "full_minus_restart_beta_rms": rms(beta_full - beta_restart),
                "prediction_m": "bend_length * (full_beta - restart_beta) / reference_beta",
                "bend_length_m": length,
                "predicted_z_difference_rms_m": rms(predicted),
                "prediction_residual_rms_m": rms(observed - predicted),
            }
    modes, z_max = wake_modes(args.lcls_root / "bmad/wakefields/longitudinal_wakes_sband.bmad")
    for voltage, voltage_value in (("zero", 0.0), ("20mv", 20e6), ("58mv", 58010690.667105)):
        with np.load(args.output / f"wake-{voltage}-off.npz") as off, np.load(args.output / f"wake-{voltage}-on.npz") as on:
            np.testing.assert_array_equal(off["mid_charge"], on["mid_charge"])
            np.testing.assert_allclose(off["mid_p0c"], on["mid_p0c"], rtol=1e-14)
            if np.ptp(off["mid_z"]) > z_max:
                raise ValueError("Wake control exceeds the wake fit range")
            position = -off["mid_z"]
            separation = position[:, None] - position[None, :]
            distance = np.maximum(separation, 0)
            potential = np.zeros_like(distance)
            for amplitude, damping, wave_number, phase in modes:
                potential += amplitude * np.exp(-damping * distance) * np.sin(
                    2 * np.pi * phase - wave_number * distance
                )
            direct = 3.095244 * (potential * ((separation > 0) + 0.5 * (separation == 0))) @ off["mid_charge"]
            observed = -(on["mid_pz"] - off["mid_pz"]) * off["mid_p0c"]
            ratio = float(observed @ direct / (direct @ direct))
            gain = voltage_value * np.cos(np.deg2rad(1.1))
            before_energy = 6e6 + gain * (0.5 - 0.5 / 256)
            before_momentum = np.sqrt(before_energy**2 - mass**2)
            results[f"wake_{voltage}"] = {
                "direct_rms_eV": rms(direct),
                "bmad_rms_eV": rms(observed),
                "bmad_over_direct_least_squares_ratio": ratio,
                "fit_residual_rms_eV": rms(observed - ratio * direct),
                "predicted_pre_mid_over_exit_p0c": float(before_momentum / off["end_p0c"][0]),
                "midpoint_on_off_z_maximum_m": float(np.max(np.abs(on["mid_z"] - off["mid_z"]))),
                "midpoint_stored_p0c_eV": float(off["mid_p0c"][0]),
                "cavity_exit_p0c_eV": float(off["end_p0c"][0]),
            }
    model = cheetah.Segment.from_lattice_json(str(args.candidate), dtype=torch.float64)
    for name in ("b", "c", "d"):
        results[f"k21_1{name}_restart_control"] = k21_control(args, model, name, mass)
    report = {
        "status": "Bmad diagnostic observations, not proof of root cause",
        "bmad_version": package["version"],
        "bmad_build": package["build"],
        "bmad_package_shared_library_sha256": library_hashes,
        "input_sha256": sha256(args.input),
        "script_sha256": sha256(Path(__file__)),
        "helper_sha256": {
            name: sha256(Path(__file__).resolve().parent.parent / name)
            for name in ("validate_injector.py", "validate_l0a.py")
        },
        "lcls_bmad_source_sha256": source_hashes(args.lcls_root / "bmad", "*.bmad"),
        "tao_init_sha256": sha256(args.lcls_root / "bmad/models/cu_hxr/tao.init"),
        "tao_startup_sha256": sha256(args.lcls_root / "bmad/tao/tao.startup"),
        "results": results,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="128-particle CATHODE Bmad input")
    parser.add_argument("--candidate", type=Path, default=Path("runs/end-source-model-010/cathode_end_candidate.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for field in ("lcls_root", "bmad_prefix", "input", "candidate", "output"):
        setattr(args, field, getattr(args, field).resolve())
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if args.worker:
        worker(args, library)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [f"bend-{wake}-{mode}" for wake in ("off", "on") for mode in ("full", "restart")]
    cases += [f"wake-{voltage}-{wake}" for voltage in ("zero", "20mv", "58mv") for wake in ("off", "on")]
    cases += ["k21-input"]
    cases += [f"k21-{name}-{wake}" for name in ("b", "c", "d") for wake in ("off", "on")]
    for case in cases:
        subprocess.run(
            [sys.executable, "-m", "archive.bmad_issue_diagnostics", "--lcls-root", str(args.lcls_root),
             "--bmad-prefix", str(args.bmad_prefix), "--input", str(args.input),
             "--candidate", str(args.candidate), "--output", str(args.output), "--worker", case],
            check=True,
        )
    summarize(args, package, library_hashes)


if __name__ == "__main__":
    main()
