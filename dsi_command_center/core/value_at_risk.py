"""Parametric value-at-risk.

    exposed_value   = throughput_tpd * price_per_tonne * disruption_days * exposure_fraction
    protected_value = exposed_value * protection_uplift

Every input is a [low, high] range drawn from registry/economics.yaml, so every
output is a range. `protection_uplift` -- the share of exposed value that
earlier warning actually preserves -- is an assumption, not a measurement.
Nothing here is audited.
"""

DISCLAIMER = "Illustrative scenario · not audited actual savings."


def exposure_fraction(score):
    """The share of a corridor's throughput actually at risk.

    This is the single value that carries the satellite observation into the
    money figure: it comes straight from the corridor exposure score.
    """
    return max(0.0, min(1.0, score / 100.0))


def disruption_days_range(economics, hazard_types, band):
    """Days of throughput lost, taking the worst hazard present.

    Hazards do not queue politely -- a corridor hit by both a flood and an
    earthquake waits out the longer of the two, it does not wait out the sum.
    Unknown hazard types are skipped rather than raising, so a registry that
    gains a hazard before economics.yaml does degrades instead of crashing.
    """
    table = economics["disruption_days"]
    candidates = [table[h][band] for h in hazard_types if h in table]
    if not candidates:
        return (0.0, 0.0)
    worst = max(candidates, key=lambda bounds: bounds[1])
    return (float(worst[0]), float(worst[1]))


def corridor_var(throughput_tpd, commodity, exposure_score, days_range, economics):
    """Protected-value range in USD for one corridor.

    Raises KeyError for an unknown commodity rather than scoring it at zero --
    a silent zero would quietly erase a commodity from the headline total.
    """
    price_lo, price_hi = economics["price_usd_per_tonne"][commodity]
    uplift_lo, uplift_hi = economics["protection_uplift"]
    fraction = exposure_fraction(exposure_score)
    days_lo, days_hi = days_range

    low = throughput_tpd * price_lo * days_lo * fraction * uplift_lo
    high = throughput_tpd * price_hi * days_hi * fraction * uplift_hi
    return (float(low), float(high))


def aggregate(ranges):
    """Sum a list of [low, high] ranges, lows with lows and highs with highs."""
    if not ranges:
        return (0.0, 0.0)
    return (
        float(sum(bounds[0] for bounds in ranges)),
        float(sum(bounds[1] for bounds in ranges)),
    )


def _scale(value):
    """Pick the display unit and divisor for a magnitude.

    Anything at or above a billion reads as "B"; from 100,000 up to a billion
    reads as "M" -- 100,000 is the smallest value that still reads as a
    nonzero "0.1M" rather than rounding away to "0.0M". Below 100,000 there
    is no unit that reads honestly, so the value renders as a plain,
    thousands-separated figure instead: a double- or triple-digit corridor
    value must not be visually indistinguishable from nothing at risk.
    """
    if value >= 1_000_000_000:
        return 1_000_000_000, "B"
    if value >= 100_000:
        return 1_000_000, "M"
    return 1, ""


def _digits(scaled, unit):
    """Billions read better with one decimal; millions read better whole
    (or with one decimal below ten); plain figures get thousands separators
    and no decimal at all."""
    if unit == "B":
        return f"{scaled:.1f}"
    if unit == "M":
        return f"{scaled:.0f}" if scaled >= 10 else f"{scaled:.1f}"
    return f"{scaled:,.0f}"


def format_usd(value):
    """Render one figure for the wall, e.g. 'USD 1.1B'.

    Invariant: a genuinely nonzero figure never renders as 'USD 0'.
    Sub-dollar amounts render as 'USD <1' instead, preserving the signal
    that risk exists even when the magnitude is below display precision.
    """
    if value <= 0:
        return "USD 0"
    divisor, unit = _scale(value)
    # A value smaller than 1 dollar in the plain figure bucket must render as "<1",
    # not rounding up to a displayed unit. This prevents overstating sub-dollar risk.
    if value < 1 and unit == "":
        return "USD <1"
    digits = _digits(value / divisor, unit)
    return f"USD {digits}{unit}"


def format_range(range_tuple):
    """Render a range with both bounds in a shared unit.

    'USD 0.8-1.5B' with a single unit suffix.

    A collapsed range -- low == high -- is not a range at all, so it renders
    as a single figure via format_usd instead of a degenerate "X-X" pair.

    Both bounds are normally displayed in the unit determined by the high
    bound's magnitude. This is safe because these ranges are built from
    bounded multiplicative factors in registry/economics.yaml: disruption
    days reach at most a 4x ratio (wildfire medium 4/1, volcanic low 2/0.5),
    cpo's price ratio is 1100/700 = 1.571x, and protection_uplift is a fixed
    2x, for a true worst case of roughly 12.6x -- e.g.
    corridor_var(1_000_000, "cpo", 100.0, disruption_days_range(ECONOMICS,
    ["wildfire"], "medium"), ECONOMICS) == (105_000_000.0, 1_320_000_000.0), which
    renders as "USD 0.1-1.3B". Legibility holds until roughly 20x, so this
    ~12.6x ceiling is comfortably inside the safe zone -- nowhere near wide
    enough for the low bound to round away to nearly zero in the shared unit.
    The result reads cleanly at distance.

    Invariant: a genuinely nonzero low bound must never render as "0.0" or "0" --
    on a wall, that reads as nothing at risk, which is exactly the failure
    format_usd's own plain-figure bucket exists to prevent for a single figure.
    When the high bound sits just above the 100,000 M threshold and the range
    is wide (e.g. the smallest corridor in the registry, riau_cpo at 2400 tpd,
    under low exposure), scaling the low bound by the high bound's unit can
    round it away to zero even though it is a real, nonzero figure. In that
    case both bounds fall back to the low bound's own unit instead -- here, that
    means both bounds render in the low bound's plain bucket, with thousands
    separators and no unit suffix. If the low bound still rounds to "0" in its
    own plain unit, it renders as "<1" to maintain the invariant that no
    genuinely nonzero figure reads as nothing at risk.

    A range can also never straddle the plain and "M" buckets in a way that
    hides the low bound: when the high bound sits below the 100,000 M
    threshold, both bounds fall in the plain bucket together and render with
    thousands separators, with no unit to round either one away in.
    """
    low, high = range_tuple
    if high <= 0:
        return "USD 0"

    if low <= 0:
        high_divisor, high_unit = _scale(high)
        return f"USD 0-{_digits(high / high_divisor, high_unit)}{high_unit}"

    if low == high:
        return format_usd(low)

    high_divisor, high_unit = _scale(high)
    low_formatted = _digits(low / high_divisor, high_unit)

    # If low would round to 0.0 or 0 in the high's unit, fall back to low's unit
    if low_formatted in ("0.0", "0"):
        high_divisor, high_unit = _scale(low)
        low_formatted = _digits(low / high_divisor, high_unit)
        # If now it's "0" in the plain bucket, replace with "<1" to maintain invariant
        if low_formatted == "0" and high_unit == "":
            low_formatted = "<1"

    return (f"USD {low_formatted}"
            f"-{_digits(high / high_divisor, high_unit)}{high_unit}")
