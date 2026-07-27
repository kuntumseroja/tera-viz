import pytest

from dsi_command_center.core.status import (
    HIGH_THRESHOLD, MEDIUM_THRESHOLD, status_for, status_text,
)


@pytest.mark.parametrize("score,expected", [
    (0.0, "clear"), (39.9, "clear"),
    (40.0, "medium"), (64.9, "medium"),
    (65.0, "high"), (100.0, "high"),
])
def test_status_for_boundaries(score, expected):
    assert status_for(score) == expected


def test_thresholds_are_exposed_for_reuse():
    assert MEDIUM_THRESHOLD == 40.0
    assert HIGH_THRESHOLD == 65.0


def test_status_text_never_returns_a_bare_colour_word():
    assert status_text("high") == "High exposure"
    assert status_text("medium") == "Elevated"
    assert status_text("clear") == "Baseline"


def test_status_text_rejects_unknown_status():
    with pytest.raises(KeyError):
        status_text("critical")


def test_clear_status_labeled_baseline_not_clear():
    """A corridor with 'clear' status still carries real value-at-risk.

    The label must not suggest zero risk. "Baseline" correctly indicates
    a mild hazard band with genuine but lower exposure, not an absence of risk.
    "Clear" beside a non-zero USD figure would read as a contradiction.
    """
    assert status_text("clear") == "Baseline"
