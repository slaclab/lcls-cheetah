import copy

import numpy as np
import pytest
from scipy.special import ndtri
from scipy.stats import qmc

from archive.analyze_wake_timing import first_crossing, residual_statistics
from archive.validate_bmad_midpoint import signal_metrics
from archive.validate_bc2_csr_refinement import SOBOL_SEED, SOURCE_SIGMAS, expanded_input
from archive.validate_cavity_wake_trace import direct_mode_potential
from archive.validate_wake_bc2 import verify_overrides, verify_source_references


def test_nested_bunch_preserves_source_and_charge():
    particles = np.ones((128, 7))
    particles[:, :6] = ndtri(qmc.Sobol(6, scramble=True, seed=SOBOL_SEED).random_base2(7)) * SOURCE_SIGMAS
    charge = np.full(128, 250e-12 / 128)
    larger, weights = expanded_input(particles, charge, 9)
    np.testing.assert_array_equal(larger[:128], particles)
    np.testing.assert_allclose(weights.sum(), charge.sum(), rtol=1e-14)
    assert larger.shape == (512, 7)
    particles[0, 0] += 1e-6
    with pytest.raises(AssertionError):
        expanded_input(particles, charge, 9)


def test_timing_statistics_and_first_crossing():
    errors = np.array([[0.0, 0.0], [1e-9, 3e-9], [-4e-9, -4e-9]])
    stats = residual_statistics(errors)
    np.testing.assert_allclose(stats["mean"], [0, 2e-9, -4e-9])
    np.testing.assert_allclose(stats["std"], [0, 1e-9, 0])
    np.testing.assert_allclose(stats["rms"] ** 2, stats["mean"] ** 2 + stats["std"] ** 2, atol=1e-32)
    points = [{"name": str(i), "index": i, "s_m": float(i)} for i in range(3)]
    crossing = first_crossing(points, stats["rms"], 2e-9)
    assert crossing["name"] == "1"
    assert crossing["previous"]["name"] == "0"
    assert first_crossing(points, stats["rms"], 5e-9) is None
    with pytest.raises(ValueError):
        residual_statistics(np.array([[np.nan]]))


def test_trial_allows_only_declared_wake_changes():
    original = {"elements": {"cav": ["Cavity", {"wake_convention": "bmad", "voltage": 1.0}]}}
    trial = copy.deepcopy(original)
    trial["elements"]["cav"][1]["wake_convention"] = "bmad_20260508"
    verify_overrides(original, trial, {"CAV": "bmad_20260508"})
    assert original["elements"]["cav"][1]["wake_convention"] == "bmad"
    trial["elements"]["cav"][1]["voltage"] = 2.0
    with pytest.raises(ValueError, match="beyond the declared"):
        verify_overrides(original, trial, {"CAV": "bmad_20260508"})


def test_source_reference_trial_preserves_lattice_strengths_and_metadata():
    original = {"elements": {"cav": ["Cavity", {"wake": True, "wake_convention": "bmad", "voltage": 1.0}]}}
    trial = copy.deepcopy(original)
    trial["elements"]["cav"][1].update(
        wake_convention="bmad_20260508_source", wake_reference_position=0.4,
    )
    references = {"CAV": {"owner": "CAV", "reference_position_m": 0.4}}
    verify_source_references(original, trial, references)
    trial["elements"]["cav"][1]["voltage"] = 2.0
    with pytest.raises(ValueError, match="beyond source wake"):
        verify_source_references(original, trial, references)
    trial["elements"]["cav"][1]["voltage"] = 1.0
    trial["elements"]["cav"][1]["wake_reference_position"] = 0.5
    with pytest.raises(ValueError, match="beyond source wake"):
        verify_source_references(original, trial, references)


def test_midpoint_wake_signal_is_not_an_equality_check():
    off = np.zeros((2, 6))
    on = off.copy()
    on[:, -1] = [100.0, -100.0]
    signal = signal_metrics(on, off)
    assert signal["rms"][-1] == 100.0
    assert "passed" not in signal


def test_direct_wake_pairs_preserve_causality_weights_and_self_term():
    z = np.array([0.0, 0.003, -0.002])
    charges = np.array([2e-12, 3e-12, 5e-12])
    modes = np.array([[4e14, 100.0, 200.0, 0.25]])

    def kernel(distance):
        return 4e14 * np.exp(-100 * distance) * np.cos(200 * distance)

    expected = [
        charges[0] * kernel(0) / 2 + charges[1] * kernel(0.003),
        charges[1] * kernel(0) / 2,
        charges[2] * kernel(0) / 2 + charges[0] * kernel(0.002) + charges[1] * kernel(0.005),
    ]
    np.testing.assert_allclose(direct_mode_potential(z, charges, modes), expected, rtol=1e-14)
    order = np.array([2, 0, 1])
    np.testing.assert_allclose(
        direct_mode_potential(z[order], charges[order], modes), np.array(expected)[order], rtol=1e-14,
    )
    with pytest.raises(ValueError, match="distinct"):
        direct_mode_potential(np.array([0.0, 0.0]), charges[:2], modes)
