import pytest

from dsi_command_center.core.value_at_risk import (
    DISCLAIMER, aggregate, corridor_var, disruption_days_range,
    exposure_fraction, format_range, format_usd,
)

ECONOMICS = {
    "price_usd_per_tonne": {"coal": [85, 130], "cpo": [700, 1100],
                            "ferro_alloy": [1200, 1800]},
    "disruption_days": {
        "flood": {"low": [0.5, 1], "medium": [1, 3], "high": [3, 7]},
        "seismic": {"low": [1, 2], "medium": [3, 10], "high": [10, 30]},
    },
    "protection_uplift": [0.15, 0.30],
}


def test_exposure_fraction_is_the_score_as_a_proportion():
    assert exposure_fraction(0.0) == 0.0
    assert exposure_fraction(40.0) == 0.4
    assert exposure_fraction(100.0) == 1.0


def test_exposure_fraction_clamps_out_of_range_input():
    assert exposure_fraction(-10.0) == 0.0
    assert exposure_fraction(140.0) == 1.0


def test_disruption_days_takes_the_worst_hazard_present():
    """A corridor hit by both flood and seismic waits out the longer one."""
    assert disruption_days_range(ECONOMICS, ["flood", "seismic"], "high") == (10.0, 30.0)
    assert disruption_days_range(ECONOMICS, ["flood"], "high") == (3.0, 7.0)


def test_disruption_days_with_no_hazards_is_zero():
    assert disruption_days_range(ECONOMICS, [], "high") == (0.0, 0.0)


def test_unknown_hazard_type_is_skipped_not_fatal():
    assert disruption_days_range(ECONOMICS, ["meteor", "flood"], "low") == (0.5, 1.0)


def test_corridor_var_multiplies_through_the_whole_chain():
    lo, hi = corridor_var(
        throughput_tpd=100000.0, commodity="coal", exposure_score=50.0,
        days_range=(3.0, 7.0), economics=ECONOMICS)

    # lo: 100000 t/d * 85 USD/t * 3 d * 0.5 exposed * 0.15 uplift
    assert lo == pytest.approx(100000 * 85 * 3 * 0.5 * 0.15)
    # hi: 100000 t/d * 130 USD/t * 7 d * 0.5 exposed * 0.30 uplift
    assert hi == pytest.approx(100000 * 130 * 7 * 0.5 * 0.30)
    assert lo < hi


def test_zero_exposure_produces_zero_value_at_risk():
    assert corridor_var(100000.0, "coal", 0.0, (3.0, 7.0), ECONOMICS) == (0.0, 0.0)


def test_var_scales_linearly_with_exposure():
    half = corridor_var(100000.0, "coal", 50.0, (3.0, 7.0), ECONOMICS)
    full = corridor_var(100000.0, "coal", 100.0, (3.0, 7.0), ECONOMICS)
    assert full[0] == pytest.approx(half[0] * 2)
    assert full[1] == pytest.approx(half[1] * 2)


def test_unknown_commodity_raises_rather_than_silently_scoring_zero():
    with pytest.raises(KeyError):
        corridor_var(1000.0, "unobtainium", 50.0, (1.0, 2.0), ECONOMICS)


def test_aggregate_sums_lows_and_highs_independently():
    assert aggregate([(1.0, 2.0), (3.0, 4.0), (0.0, 0.5)]) == (4.0, 6.5)


def test_aggregate_of_nothing_is_zero():
    assert aggregate([]) == (0.0, 0.0)


@pytest.mark.parametrize("value,expected", [
    (0.0, "USD 0"),
    (940_000.0, "USD 0.9M"),
    (210_000_000.0, "USD 210M"),
    (1_100_000_000.0, "USD 1.1B"),
    (3_600_000_000.0, "USD 3.6B"),
])
def test_format_usd(value, expected):
    assert format_usd(value) == expected


def test_format_range_collapses_a_shared_unit():
    assert format_range((800_000_000.0, 1_500_000_000.0)) == "USD 0.8-1.5B"
    assert format_range((210_000_000.0, 340_000_000.0)) == "USD 210-340M"


def test_format_range_renders_both_bounds_in_the_higher_unit():
    """Mixed-unit range is harder to read at a distance than a shared-unit one."""
    assert format_range((900_000_000.0, 2_400_000_000.0)) == "USD 0.9-2.4B"


def test_format_range_widest_realistic_spread():
    """The widest ratio the economics assumptions can produce still reads cleanly.

    This is roughly the widest spread realistically achievable from bounded
    multiplicative factors in the economics (price ~1.5x, disruption days ~2-3x,
    uplift 2x), and the low bound must still be legible in the shared unit.
    """
    assert format_range((400_000_000.0, 3_600_000_000.0)) == "USD 0.4-3.6B"


def test_disclaimer_is_the_exact_required_string():
    assert DISCLAIMER == "Illustrative scenario · not audited actual savings."
