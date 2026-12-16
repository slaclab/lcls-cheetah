"""Compare Bmad's L0A midpoint wake with an independent particle-pair sum."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from validate_l0a import wake_modes


def direct_potential(positions, charges, modes, length):
    separation = positions[:, None] - positions[None, :]
    distance = np.maximum(separation, 0)
    wake = np.zeros_like(distance)
    for amplitude, damping, wave_number, phase in modes:
        wake += amplitude * np.exp(-damping * distance) * np.sin(
            2 * np.pi * phase - wave_number * distance
        )
    return length * (wake * ((separation > 0) + 0.5 * (separation == 0))) @ charges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lcls-root", type=Path, required=True)
    parser.add_argument("--tao-lib", type=Path, required=True)
    parser.add_argument("--input-bmad", type=Path, required=True)
    parser.add_argument("--rf-steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rf_steps < 2 or args.rf_steps % 2:
        parser.error("Use even RF step counts of at least two")
    root = args.lcls_root.resolve()
    os.environ["LCLS_LATTICE"] = str(root)
    from pytao import Tao

    tao = Tao(
        init_file=str(root / "bmad/models/cu_hxr/tao.init"),
        noplot=True,
        so_lib=str(args.tao_lib.resolve(strict=True)),
    )
    modes, z_max = wake_modes(root / "bmad/wakefields/longitudinal_wakes_sband.bmad")
    attrs = tao.ele_gen_attribs("L0A")
    input_coords = np.loadtxt(args.input_bmad.resolve(strict=True), ndmin=2)
    if input_coords.shape[1] != 6 or input_coords.shape[0] < 2:
        raise ValueError("Expected a Bmad input file with at least two six-coordinate particles")
    species_mass = 510998.95
    results = {}
    arrays = {}
    for n in (args.rf_steps,):
        tao.cmd("set global lattice_calc_on = T")
        tao.cmd(f"set ele L0A n_rf_steps = {n}")
        if any(tao.ele_gen_attribs(f"L0A#{i}")["N_RF_STEPS"] != n for i in range(1, 8)):
            raise ValueError("RF steps not propagated to all L0A slices")
        for command in (
            "set global lattice_calc_on = F",
            f"set beam_init position_file = {args.input_bmad.resolve(strict=True)}",
            f"set beam_init n_particle = {len(input_coords)}",
            "set beam_init n_bunch = 1",
            "set beam_init track_start = CATHODE",
            "set beam_init track_end = L0AWAKE",
            "set beam saved_at = *",
            "set beam always_reinit = F",
            "set bmad_com lr_wakes_on = F",
            "set bmad_com radiation_damping_on = F",
            "set bmad_com radiation_fluctuations_on = F",
            "set bmad_com aperture_limit_on = F",
            "set bmad_com csr_and_space_charge_on = F",
        ):
            tao.cmd(command)
        values = {}
        for label, on in (("off", "F"), ("on", "T")):
            print(f"Bmad midpoint: RF steps={n}, wake={label}", flush=True)
            tao.cmd(f"set bmad_com sr_wakes_on = {on}")
            tao.track_beam(use_progress_bar=False)
            point = {
                key: tao.bunch1("L0AMID", key)
                for key in ("z", "pz", "p0c", "charge", "state")
            }
            if not np.all(point["state"] == 1) or len(point["state"]) == 0:
                raise ValueError("Bmad lost or omitted particles")
            values[label] = point
        off, on = values["off"], values["on"]
        np.testing.assert_array_equal(off["charge"], on["charge"])
        np.testing.assert_allclose(off["p0c"], on["p0c"], rtol=1e-14)
        if np.ptp(off["z"]) > z_max:
            raise ValueError("Input exceeds the wake fit range")
        direct = direct_potential(-off["z"], np.abs(off["charge"]), modes, attrs["L"])
        bmad = -(on["pz"] - off["pz"]) * off["p0c"]
        ratio = float(np.dot(bmad, direct) / np.dot(direct, direct))
        energy_before_mid = attrs["E_TOT_START"] + attrs["VOLTAGE"] * np.cos(
            2 * np.pi * attrs["PHI0"]
        ) * (0.5 - 0.5 / n)
        p_before_mid = np.sqrt(energy_before_mid**2 - species_mass**2)
        predicted_ratio = p_before_mid / attrs["P0C"]
        results[str(n)] = {
            "rf_steps": n,
            "particle_count": len(direct),
            "direct_rms_eV": float(np.sqrt(np.mean(direct**2))),
            "bmad_rms_eV": float(np.sqrt(np.mean(bmad**2))),
            "direct_vs_bmad_rms_eV": float(np.sqrt(np.mean((direct - bmad)**2))),
            "least_squares_ratio_bmad_to_direct": ratio,
            "p_before_mid_over_lord_exit_p": float(predicted_ratio),
            "ratio_difference": float(ratio - predicted_ratio),
            "fit_residual_rms_eV": float(np.sqrt(np.mean((bmad - ratio * direct)**2))),
            "max_z_change_m": float(np.max(np.abs(on["z"] - off["z"]))),
            "midpoint_stored_p0c_eV": float(off["p0c"][0]),
            "hypothesis": "ratio comparison is diagnostic only; not a verified cause or correction",
        }
        arrays[f"direct_{n}"] = direct
        arrays[f"bmad_{n}"] = bmad
        arrays[f"z_off_{n}"] = off["z"]
        arrays[f"charge_{n}"] = off["charge"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "midpoint.npz", **arrays)
    report = {
        "status": "Bmad midpoint diagnostic; not a validation or correction",
        "source": str(root / "bmad/models/cu_hxr/tao.init"),
        "library": str(args.tao_lib.resolve()),
        "input": str(args.input_bmad.resolve()),
        "results": results,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
