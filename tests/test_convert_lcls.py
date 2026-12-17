from types import SimpleNamespace

import numpy as np
import pytest

from convert_lcls import parse_wake_overrides, source_wake_reference
from archive.validate_end_wake_replays import metrics, point_index
from validate_l0a import wake_modes


def test_wake_overrides_are_explicit_and_case_insensitive():
    assert parse_wake_overrides([
        "k21_1b=bmad", "L0A=bmad_20260508", "K21_3C=bmad_20260508_post_midpoint"
    ]) == {
        "K21_1B": "bmad",
        "L0A": "bmad_20260508",
        "K21_3C": "bmad_20260508_post_midpoint",
    }


@pytest.mark.parametrize(
    "start,end,position",
    [
        (51.141773941780315, 54.185873941780315, 1.5220500000000001),
        (118.92067394178035, 121.96477394178035, 1.5220499999999930),
    ],
)
def test_source_reference_keeps_binary_tao_position_precision(start, end, position):
    values = {"ele::4[s]": start, "ele::5[s]": end}
    tao = SimpleNamespace(
        evaluate=lambda expression: np.array([values[expression]]),
        ele_gen_attribs=lambda name: {"L": 3.0441},
    )
    reference = [{"name": "ACCEL", "key": "Lcavity", "ix_ele": 5}]
    assert source_wake_reference(tao, "ACCEL", reference)["reference_position_m"] == position


def test_source_reference_selects_upstream_slave_at_midpoint():
    length = 3.0441
    values = {"ele::4[s]": 0.0, "ele::5[s]": length / 2, "ele::6[s]": length}
    tao = SimpleNamespace(
        evaluate=lambda expression: np.array([values[expression]]),
        ele_gen_attribs=lambda name: {"L": length if name == "ACCEL" else length / 2},
    )
    reference = [
        {"name": f"ACCEL#{part}", "key": "Lcavity", "ix_ele": index}
        for part, index in ((1, 5), (2, 6))
    ]
    result = source_wake_reference(tao, "ACCEL", reference)
    assert result["piece"] == "ACCEL#1"
    assert 0 < length / 2 - result["reference_position_m"] < 2e-10


def test_source_reference_uses_exit_when_wake_is_in_last_super_slave():
    length = 3.0441
    values = {"ele::4[s]": 0.0, "ele::5[s]": 0.4, "ele::6[s]": length}
    lengths = {"ACCEL": length, "5": 0.4, "6": length - 0.4}
    tao = SimpleNamespace(
        evaluate=lambda expression: np.array([values[expression]]),
        ele_gen_attribs=lambda name: {"L": lengths[name]},
    )
    reference = [
        {"name": f"ACCEL#{part}", "key": "Lcavity", "ix_ele": index}
        for part, index in ((1, 5), (2, 6))
    ]
    result = source_wake_reference(tao, "ACCEL", reference)
    assert result["piece"] == "ACCEL#2"
    assert result["slice_reference_position_m"] < length / 2
    assert result["reference_position_m"] == length
    assert result["reference_rule"] == "last_super_slave_exit"


@pytest.mark.parametrize(
    "values",
    [["K21_1B"], ["=bmad"], ["K21_1B=unknown"], ["L0A=bmad", "l0a=bmad"]],
)
def test_invalid_wake_overrides_are_rejected(values):
    with pytest.raises(ValueError):
        parse_wake_overrides(values)


def test_wall_wake_modes_require_expected_length_scaling(tmp_path):
    source = tmp_path / "wall.bmad"
    source.write_text(
        "{scale_with_length = F, longitudinal = {4e14, 10, 20, 0.25, none}, z_max = 2}"
    )
    modes, maximum = wake_modes(source, scale_with_length=False)
    assert modes.tolist() == [[4e14, 10, 20, 0.25]]
    assert maximum == 2
    with pytest.raises(ValueError, match="length scaling"):
        wake_modes(source)


def test_replay_metrics_reject_nonfinite_and_enforce_energy_budget():
    actual = np.zeros((2, 6))
    expected = actual.copy()
    actual[:, 5] = [9.0, 11.0]
    assert not metrics(actual, expected)["passed"]
    actual[:, 5] = 9.0
    assert metrics(actual, expected)["passed"]
    actual[0, 4] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        metrics(actual, expected)


def test_replay_checkpoint_must_be_unique():
    report = {"cases": {"wake": {"per_exit": [{"name": "START"}, {"name": "END"}]}}}
    assert point_index(report, "END") == 1
    report["cases"]["wake"]["per_exit"].append({"name": "END"})
    with pytest.raises(ValueError, match="Expected one saved checkpoint"):
        point_index(report, "END")
