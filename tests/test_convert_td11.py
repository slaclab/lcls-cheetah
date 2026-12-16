import pytest

from convert_td11 import parse_wake_overrides


def test_wake_overrides_are_explicit_and_case_insensitive():
    assert parse_wake_overrides(["k21_1b=bmad", "L0A=bmad_20260508"]) == {
        "K21_1B": "bmad",
        "L0A": "bmad_20260508",
    }


@pytest.mark.parametrize(
    "values",
    [["K21_1B"], ["=bmad"], ["K21_1B=unknown"], ["L0A=bmad", "l0a=bmad"]],
)
def test_invalid_wake_overrides_are_rejected(values):
    with pytest.raises(ValueError):
        parse_wake_overrides(values)
