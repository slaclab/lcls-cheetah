"""Test selected cavity wake normalizations against Bmad RF-step scans."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import cheetah
from cheetah.utils.bmadx import cheetah_to_bmad_coords
from archive.validate_end_wake_replays import CASES, metrics
from validate_injector import SWITCHES, sha256, source_hashes, verify_bmad_libraries
from validate_l0a import read_bmad
from validate_lcls import physical


STEPS = (499, 500, 999, 1000, 2000)
SLAVE_STARTS = {"K21_1B": "ZLIN01", "K21_1C": "DAQA2"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--bmad-prefix", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cavity", choices=("K21_1B", "K21_1C", "K21_3C", "K21_3D", "K21_4B", "K22_1A"), default="K21_3C")
    parser.add_argument("--rf-steps", type=int, nargs="+", default=list(STEPS))
    parser.add_argument("--trace-library", type=Path, help="optional separately compiled Bmad diagnostic hook")
    parser.add_argument("--trace-mode", choices=("passive", "active"), default="passive")
    parser.add_argument("--upstream-drift-shift", type=float, default=0.0, help="diagnostic DL00 length change before the replay launch [m]")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--wake", choices=("off", "on"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.worker is None) != (args.wake is None):
        parser.error("--worker and --wake must be provided together")
    if (
        not args.rf_steps or any(step < 2 for step in args.rf_steps)
        or len(set(args.rf_steps)) != len(args.rf_steps)
        or (args.worker is not None and args.worker < 2)
    ):
        parser.error("RF step counts must be distinct integers >= 2")
    if not np.isfinite(args.upstream_drift_shift):
        parser.error("Upstream drift shift must be finite")
    if args.upstream_drift_shift and args.worker is None:
        parser.error("Upstream drift shifts are worker-only diagnostics")
    start = SLAVE_STARTS[args.cavity] if args.cavity in SLAVE_STARTS else CASES[args.cavity][0]
    root = args.lcls_root.resolve()
    model_path = args.candidate.resolve() / "cathode_end_candidate.json"
    config = json.loads((model_path.parent / "conversion.json").read_text())
    if config["scope"] != ["CATHODE", "END"] or sha256(model_path) != config["provenance"]["model_sha256"]:
        raise ValueError("Invalid candidate model")
    if source_hashes(root / "bmad", "*.bmad") != config["provenance"]["lcls_bmad_source_sha256"]:
        raise ValueError("LCLS source differs from conversion")
    if source_hashes(Path(cheetah.__file__).parent, "*.py") != config["provenance"]["cheetah_python_source_sha256"]:
        raise ValueError("Cheetah source differs from conversion")
    library, package, library_hashes = verify_bmad_libraries(args.bmad_prefix)
    if package["version"] != config["provenance"]["bmad_version"] or library_hashes != config["provenance"]["bmad_package_shared_library_sha256"]:
        raise ValueError("Bmad package differs from conversion")
    os.environ["LCLS_LATTICE"] = str(root)
    torch.set_num_threads(1)
    source = np.load(args.input, allow_pickle=False)
    particles = np.column_stack((source["input"], np.ones(len(source["input"]))))
    charges, energy = source["charges"], float(source["input_energy"])
    if particles.shape != (len(charges), 7) or not np.isfinite(particles).all() or not np.isfinite(charges).all() or np.any(charges <= 0):
        raise ValueError("Invalid replay input")
    beam = cheetah.ParticleBeam(
        torch.from_numpy(particles), torch.tensor(energy, dtype=torch.float64),
        torch.from_numpy(charges.copy()), dtype=torch.float64,
    )
    mass = beam.species.mass_eV.item()
    output = args.output.resolve()
    if args.worker is not None:
        from pytao import Tao

        coords, p0c = cheetah_to_bmad_coords(beam.particles, beam.energy, beam.species.mass_eV)
        input_path = output / f"input-{args.worker}-{args.wake}.bmad"
        np.savetxt(
            input_path, coords.numpy(), fmt="%.17g",
            header=f"species = electron\np0c = {p0c.item():.17g}\nstate = alive\ncharge_tot = {charges.sum():.17g}\n! x px y py z pz",
            comments="#",
        )
        tao = Tao(init_file=str(root / "bmad/models/cu_hxr/tao.init"), noplot=True, so_lib=str(library))
        if str(library) not in Path("/proc/self/maps").read_text():
            raise RuntimeError("The requested Tao library is not mapped")
        if args.upstream_drift_shift:
            drift = tao.ele_head("DL00")
            if drift["key"] != "Drift" or drift["ix_ele"] >= tao.ele_head(start)["ix_ele"]:
                raise ValueError("Placement control must be a drift strictly before the replay launch")
            old_length = tao.ele_gen_attribs("DL00")["L"]
            tao.cmd(f"set ele DL00 l = {old_length + args.upstream_drift_shift:.17g}")
            np.testing.assert_allclose(
                tao.ele_gen_attribs("DL00")["L"] - old_length,
                args.upstream_drift_shift, rtol=0, atol=1e-15,
            )
        tao.cmd(f"set ele {args.cavity} n_rf_steps = {args.worker}")
        attribs = tao.ele_gen_attribs(args.cavity)
        if attribs["N_RF_STEPS"] != args.worker:
            raise ValueError("Bmad RF-step setting did not take effect")
        pieces = [
            name for name in tao.lat_list(f"{start}:END", "ele.name")
            if name == args.cavity or name.startswith(args.cavity + "#")
        ]
        if not pieces:
            raise ValueError(f"No tracking pieces for {args.cavity}")
        exit_name = pieces[-1]
        for command in (
            "set global lattice_calc_on = F",
            f"set beam_init position_file = {input_path}",
            f"set beam_init n_particle = {beam.num_particles}",
            "set beam_init n_bunch = 1",
            f"set beam_init track_start = {start}",
            f"set beam_init track_end = {exit_name}",
            "set beam saved_at = *",
            "set beam always_reinit = F",
        ):
            tao.cmd(command)
        for switch in SWITCHES:
            tao.cmd(f"set bmad_com {switch} = F")
        tao.cmd(f"set bmad_com sr_wakes_on = {'T' if args.wake == 'on' else 'F'}")
        if args.trace_library is not None:
            os.environ["BMAD_WAKE_TRACE_PREFIX"] = str(output / f"trace-{args.worker}-{args.wake}")
            hook = ctypes.CDLL(str(args.trace_library.resolve()))
            hook.install_wake_trace.argtypes = [ctypes.c_int]
            hook.install_wake_trace.restype = None
            hook.close_wake_trace.argtypes = []
            hook.close_wake_trace.restype = None
            symbol = "__bmad_routine_interface_MOD_track1_wake_hook_ptr"
            tao_hook = ctypes.c_void_p.in_dll(ctypes.CDLL(str(library)), symbol)
            if ctypes.addressof(tao_hook) != ctypes.addressof(ctypes.c_void_p.in_dll(hook, symbol)):
                raise RuntimeError("Trace hook is not bound to Tao's Bmad implementation")
            hook.install_wake_trace(int(args.trace_mode == "active"))
            if tao_hook.value is None:
                raise RuntimeError("Bmad diagnostic hook was not installed")
        tao.track_beam(use_progress_bar=False)
        if args.trace_library is not None:
            hook.close_wake_trace()
        actual_input, _, actual_energy, _ = read_bmad(tao, start, beam)
        np.testing.assert_allclose(actual_input, source["input"], rtol=1e-10, atol=1e-13)
        np.testing.assert_allclose(actual_energy, energy, rtol=1e-12)
        result, _, result_energy, _ = read_bmad(tao, exit_name, beam)
        np.savez_compressed(
            output / f"bmad-{args.worker}-{args.wake}.npz",
            result=physical(result, result_energy, mass),
            p0c_start=attribs["P0C_START"], p0c_end=attribs["P0C"],
            energy_start=attribs["E_TOT_START"], energy_end=attribs["E_TOT"],
            upstream_drift_shift_m=args.upstream_drift_shift,
        )
        return 0

    output.mkdir(parents=True, exist_ok=False)
    for steps in args.rf_steps:
        for wake in ("off", "on"):
            subprocess.run([
                sys.executable, "-m", "archive.validate_k21_wake_rf_steps", "--lcls-root", str(root),
                "--bmad-prefix", str(args.bmad_prefix.resolve()), "--candidate", str(model_path.parent),
                "--input", str(args.input.resolve()), "--output", str(output),
                "--cavity", args.cavity,
                "--worker", str(steps), "--wake", wake,
                *(["--trace-library", str(args.trace_library.resolve()), "--trace-mode", args.trace_mode]
                  if args.trace_library is not None else []),
            ], check=True)
    model = cheetah.Segment.from_lattice_json(str(model_path), dtype=torch.float64)
    matches = [element for element in model.elements if element.name.upper() == args.cavity]
    if len(matches) != 1 or not isinstance(matches[0], cheetah.Cavity):
        raise ValueError(f"Expected one {args.cavity} cavity")
    cavity = matches[0]
    original_modes = cavity.wake_modes.clone()
    cases, arrays = {}, {}
    for steps in args.rf_steps:
        with np.load(output / f"bmad-{steps}-off.npz") as saved_off:
            b_off = saved_off["result"]
            reference = {key: float(saved_off[key]) for key in ("p0c_start", "p0c_end", "energy_start", "energy_end")}
        with np.load(output / f"bmad-{steps}-on.npz") as saved_on:
            b_on = saved_on["result"]
            for key, value in reference.items():
                np.testing.assert_equal(saved_on[key], value)
        signal = b_on - b_off
        if np.sqrt(np.mean(signal[:, 5] ** 2)) <= 1e-3:
            raise ValueError("No Bmad wake response")
        cavity.num_steps = steps
        cavity.wake_num_bins = 524288
        cavity.wake = False
        with torch.no_grad():
            mid = cavity.track_slice(beam, 0.0, 0.5, beam.energy)
            c_off_beam = cavity.track(beam)
        c_off = physical(c_off_beam.particles[:, :6].numpy(), c_off_beam.energy.item(), mass)
        gain = -cavity.voltage * cavity.phase.deg2rad().cos() * beam.species.num_elementary_charges
        # A midpoint RF kick exists only for an even number of symmetric steps.
        after_mid = mid.energy + (gain / steps if steps % 2 == 0 else 0)
        correction = ((after_mid.square() - mass**2) / (mid.energy.square() - mass**2)).sqrt()
        predictions = {}
        for name, factor in (("pre_midpoint", 1.0), ("post_midpoint", correction)):
            cavity.wake_modes = original_modes.clone()
            cavity.wake_modes[:, 0] *= factor
            cavity.wake_convention = "bmad_20260508"
            cavity.wake = True
            with torch.no_grad():
                tracked = cavity.track(beam)
            c_on = physical(tracked.particles[:, :6].numpy(), tracked.energy.item(), mass)
            predictions[name] = {
                "total": metrics(c_on, b_on),
                "induced_signal": metrics(c_on - c_off, signal),
            }
            predicted_signal = (c_on - c_off)[:, 5]
            denominator = float(predicted_signal @ predicted_signal)
            if denominator <= 0 or not np.isfinite(denominator):
                raise ValueError("No finite Cheetah wake signal for normalization fit")
            ratio = float(signal[:, 5] @ predicted_signal / denominator)
            predictions[name]["bmad_over_prediction_signal_fit"] = ratio
            predictions[name]["fit_residual_rms_eV"] = float(
                np.sqrt(np.mean((signal[:, 5] - ratio * predicted_signal) ** 2))
            )
            arrays[f"{steps}-{name}"] = c_on
        cavity.wake_modes = original_modes.clone()
        cavity.wake_convention = "bmad_20260508_post_midpoint"
        with torch.no_grad():
            tracked = cavity.track(beam)
        c_on = physical(tracked.particles[:, :6].numpy(), tracked.energy.item(), mass)
        np.testing.assert_allclose(c_on, arrays[f"{steps}-post_midpoint"], rtol=1e-14, atol=1e-12)
        predictions["implemented_post_midpoint"] = {
            "total": metrics(c_on, b_on),
            "induced_signal": metrics(c_on - c_off, signal),
        }
        arrays[f"{steps}-implemented_post_midpoint"] = c_on
        if cavity.wake_reference_position is not None:
            cavity.wake_convention = "bmad_20260508_source"
            with torch.no_grad():
                tracked = cavity.track(beam)
            source_on = physical(tracked.particles[:, :6].numpy(), tracked.energy.item(), mass)
            predictions["source_bookkeeping"] = {
                "total": metrics(source_on, b_on),
                "induced_signal": metrics(source_on - c_off, signal),
            }
            arrays[f"{steps}-source_bookkeeping"] = source_on
        cases[str(steps)] = {
            "bmad_signal_rms_eV": float(np.sqrt(np.mean(signal[:, 5] ** 2))),
            "off_transport": metrics(c_off, b_off),
            "bmad_reference_at_cavity_boundaries": reference,
            "cheetah_pre_midpoint_reference_energy_eV": float(mid.energy),
            "cheetah_post_midpoint_reference_energy_eV": float(after_mid),
            "inferred_bmad_normalization_momentum_eV": float(
                (mid.energy.square() - mass**2).sqrt()
                * predictions["pre_midpoint"]["bmad_over_prediction_signal_fit"]
            ),
            "post_over_pre_reference_momentum": float(correction),
            "predictions": predictions,
        }
        arrays[f"{steps}-cheetah-off"] = c_off
    np.savez_compressed(output / "cheetah.npz", **arrays)
    result = {
        "status": "local RF-step diagnostic; inferred normalization is not a direct Bmad midpoint measurement",
        "cavity": args.cavity,
        "entrance": start,
        "rf_steps": args.rf_steps,
        "energy_rms_limit_eV": 10.0,
        "energy_max_limit_eV": 50.0,
        "wake_bins": 524288,
        "cases": cases,
        "input_sha256": sha256(args.input),
        "candidate_sha256": sha256(model_path),
        "runner_sha256": sha256(Path(__file__)),
        "bmad_package_shared_library_sha256": library_hashes,
        "trace": None if args.trace_library is None else {
            "library": str(args.trace_library.resolve()),
            "library_sha256": sha256(args.trace_library),
            "mode": args.trace_mode,
        },
    }
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if all(
        case["off_transport"]["passed"] and any(
            prediction["induced_signal"]["passed"] for prediction in case["predictions"].values()
        )
        for case in cases.values()
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
