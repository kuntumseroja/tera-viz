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
    assert status_text("clear") == "Clear"


def test_status_text_rejects_unknown_status():
    with pytest.raises(KeyError):
        status_text("critical")
