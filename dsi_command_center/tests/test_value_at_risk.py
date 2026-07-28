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
    "events_per_year": [1, 4],
    "uncertainty_band": 0.33,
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


def test_corridor_var_builds_a_central_estimate_with_a_stated_uncertainty_band():
    """corridor_var no longer multiplies each factor's own [low, high] range
    straight through -- that required price, duration, and uplift to all be
    simultaneously best-case just to produce a "low" figure. It now takes the
    midpoint of every factor (price, days, uplift, events_per_year) to build
    one central annual estimate, then displays `central * (1 - band)` to
    `central * (1 + band)` using economics.yaml's `uncertainty_band`.
    """
    lo, hi = corridor_var(
        throughput_tpd=100000.0, commodity="coal", exposure_score=50.0,
        days_range=(3.0, 7.0), economics=ECONOMICS)

    price_mid, days_mid, uplift_mid, events_mid = 107.5, 5.0, 0.225, 2.5
    central = 100000 * price_mid * days_mid * 0.5 * uplift_mid * events_mid

    assert lo == pytest.approx(central * (1 - 0.33))
    assert hi == pytest.approx(central * (1 + 0.33))
    assert lo < hi


def test_corridor_var_low_to_high_ratio_stays_near_two_not_nine():
    """The old model multiplied four independent [low, high] ranges through,
    which produced a ~9x low-to-high spread -- the low bound required price,
    duration, and uplift to all land at their best case at once, which is not
    a low estimate, it is a compounded tail. The new model's ratio is fixed
    by `uncertainty_band` alone: (1 + band) / (1 - band), about 2x at 0.33 --
    regardless of which corridor, commodity, or hazard band produced it.
    """
    lo, hi = corridor_var(100000.0, "coal", 50.0, (3.0, 7.0), ECONOMICS)
    ratio = hi / lo
    assert ratio == pytest.approx(1.985, abs=0.05)
    assert ratio < 3.0


def test_zero_exposure_produces_zero_value_at_risk():
    assert corridor_var(100000.0, "coal", 0.0, (3.0, 7.0), ECONOMICS) == (0.0, 0.0)


def test_var_scales_linearly_with_exposure():
    half = corridor_var(100000.0, "coal", 50.0, (3.0, 7.0), ECONOMICS)
    full = corridor_var(100000.0, "coal", 100.0, (3.0, 7.0), ECONOMICS)
    assert full[0] == pytest.approx(half[0] * 2)
    assert full[1] == pytest.approx(half[1] * 2)


def test_unknown_commodity_raises_rather_than_silently_scoring_zero():
    """A KeyError from any unrelated cause (a broken hazard lookup, a bad
    days_range unpack) must not satisfy this test -- it has to be the
    unknown commodity itself that failed the lookup."""
    with pytest.raises(KeyError) as exc_info:
        corridor_var(1000.0, "unobtainium", 50.0, (1.0, 2.0), ECONOMICS)
    assert exc_info.value.args[0] == "unobtainium"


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


@pytest.mark.parametrize("value,expected", [
    (500, "USD 500"),
    (63.75, "USD 64"),
    (94_000, "USD 94,000"),
    (100_000, "USD 0.1M"),
    (940_000, "USD 0.9M"),
    (210_000_000, "USD 210M"),
    (1_100_000_000, "USD 1.1B"),
])
def test_format_usd_below_the_scaling_threshold_renders_as_a_plain_figure(value, expected):
    """A double- or triple-digit corridor value must not silently round to
    'USD 0.0M' -- that would be visually indistinguishable from nothing at
    risk. Below 100,000 it renders as a plain, comma-separated figure; at or
    above 100,000 the existing M/B behaviour is unchanged."""
    assert format_usd(value) == expected


def test_format_range_collapses_a_shared_unit():
    assert format_range((800_000_000.0, 1_500_000_000.0)) == "USD 0.8-1.5B"
    assert format_range((210_000_000.0, 340_000_000.0)) == "USD 210-340M"


def test_format_range_renders_both_bounds_in_the_higher_unit():
    """Mixed-unit range is harder to read at a distance than a shared-unit one."""
    assert format_range((900_000_000.0, 2_400_000_000.0)) == "USD 0.9-2.4B"


def test_format_range_widest_realistic_spread():
    """Under the old model the widest ratio came from compounding independent
    factor ranges (disruption days, price, protection_uplift) and reached
    roughly 12.6x. corridor_var no longer produces a range that way -- every
    range now has exactly the same low-to-high ratio, set once by
    economics.yaml's `uncertainty_band` (0.33): (1 + 0.33) / (1 - 0.33),
    about 2x. There is no wider or narrower case to hit; this test instead
    pins that this shared ~2x ratio renders legibly at a representative
    magnitude -- legibility holds until roughly 20x, so 2x is comfortably
    inside the safe zone.
    """
    high = 1_320_000_000.0
    low = high * (1 - 0.33) / (1 + 0.33)
    assert format_range((low, high)) == "USD 0.7-1.3B"


def test_format_range_both_bounds_below_the_scaling_threshold():
    """When the high bound itself is under 100,000, both bounds render in the
    plain bucket -- there is no unit to round either one away to zero in, so
    the plain/M boundary can never hide a low bound for a range like this."""
    assert format_range((5_000.0, 94_000.0)) == "USD 5,000-94,000"


def test_format_range_zero_low_bound():
    assert format_range((0.0, 1_500_000_000.0)) == "USD 0-1.5B"


def test_format_range_falls_back_to_the_low_bound_unit_to_avoid_rounding_it_to_zero():
    """The high bound (150,000) sits just above the M threshold, but scaling
    the nonzero low bound (11,933) by that unit rounds it to 'USD 0.0M' --
    visually indistinguishable from nothing at risk. format_range must
    handle this pair correctly regardless of what ratio corridor_var itself
    produces day to day -- this test exercises the fallback logic directly
    with a wide, arbitrary pair rather than one taken from a live corridor_var
    call. The fix must fall back to the low bound's own (plain) unit
    instead."""
    assert format_range((11_933.0, 150_000.0)) == "USD 11,933-150,000"


def test_format_range_equal_bounds_reads_as_a_single_figure():
    """A range whose ends are identical is not a range -- it should read as
    one figure via format_usd, not as 'USD 1.5-1.5B'."""
    assert format_range((1_500_000_000.0, 1_500_000_000.0)) == "USD 1.5B"


def test_format_range_both_bounds_zero():
    assert format_range((0.0, 0.0)) == "USD 0"


def test_disclaimer_is_the_exact_required_string():
    assert DISCLAIMER == "Illustrative scenario · not audited actual savings."


@pytest.mark.parametrize("value,expected", [
    (0.0, "USD 0"),
    (-5.0, "USD 0"),
    (0.001, "USD <1"),
    (0.3, "USD <1"),
    (0.5, "USD <1"),
    (0.9, "USD <1"),
    (1.0, "USD 1"),
    (500.0, "USD 500"),
    (94_000.0, "USD 94,000"),
    (100_000.0, "USD 0.1M"),
    (940_000.0, "USD 0.9M"),
    (210_000_000.0, "USD 210M"),
    (1_100_000_000.0, "USD 1.1B"),
])
def test_format_usd_sub_dollar_figures_render_as_less_than_one(value, expected):
    """A nonzero value that would round to 'USD 0' instead renders as 'USD <1'.

    On an executive wall, 'USD 0' reads as nothing at risk, which is wrong for
    a genuinely nonzero but sub-dollar figure. This invariant must hold for
    all inputs, and it holds whether the value comes from the direct caller or
    through continuous exposure scores."""
    assert format_usd(value) == expected


@pytest.mark.parametrize("range_tuple,expected", [
    ((0.3, 1_000_000_000.0), "USD <1-1,000,000,000"),
    ((0.0, 500_000.0), "USD 0-0.5M"),
    ((11_933.0, 150_000.0), "USD 11,933-150,000"),
    ((105_000_000.0, 1_320_000_000.0), "USD 0.1-1.3B"),
    ((800_000_000.0, 1_500_000_000.0), "USD 0.8-1.5B"),
    ((210_000_000.0, 340_000_000.0), "USD 210-340M"),
    ((1_500_000_000.0, 1_500_000_000.0), "USD 1.5B"),
])
def test_format_range_sub_dollar_low_bound_renders_as_less_than_one(range_tuple, expected):
    """A range with a nonzero low bound that would round to zero in the shared
    unit must render the low bound as '<1' instead, maintaining the invariant
    that no genuinely nonzero figure reads as nothing at risk."""
    assert format_range(range_tuple) == expected
