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

    Anything at or above a billion reads as "B"; everything else -- however
    small -- reads as "M". There is no unitless bucket: a wall figure like
    940,000 must read as "0.9M", not as a bare six-digit number.
    """
    if value >= 1_000_000_000:
        return 1_000_000_000, "B"
    return 1_000_000, "M"


def _digits(scaled, unit):
    """Billions read better with one decimal; millions read better whole."""
    if unit == "B":
        return f"{scaled:.1f}"
    return f"{scaled:.0f}" if scaled >= 10 else f"{scaled:.1f}"


def format_usd(value):
    """Render one figure for the wall, e.g. 'USD 1.1B'."""
    if value <= 0:
        return "USD 0"
    divisor, unit = _scale(value)
    return f"USD {_digits(value / divisor, unit)}{unit}"


def format_range(range_tuple):
    """Render a range, collapsing the unit when both bounds share one.

    'USD 0.8-1.5B' rather than 'USD 0.8B-1.5B'.

    The two bounds can land in different natural units (low in the
    hundreds of millions, high in the billions). When they are close
    enough together to be the same order of magnitude -- the high bound
    is not more than double the low one -- both are shown in the higher,
    shared unit ('USD 0.8-1.5B'). When the range is wide enough that the
    low bound would round away to almost nothing in the higher unit, each
    bound keeps its own natural unit instead ('USD 900M-2.4B'), so the
    spread is not hidden.
    """
    low, high = range_tuple
    if high <= 0:
        return "USD 0"

    high_divisor, high_unit = _scale(high)

    if low <= 0:
        return f"USD 0-{_digits(high / high_divisor, high_unit)}{high_unit}"

    low_divisor, low_unit = _scale(low)

    if low_unit == high_unit:
        return (f"USD {_digits(low / low_divisor, low_unit)}"
                f"-{_digits(high / high_divisor, high_unit)}{high_unit}")

    if high <= 2 * low:
        return (f"USD {_digits(low / high_divisor, high_unit)}"
                f"-{_digits(high / high_divisor, high_unit)}{high_unit}")

    return (f"USD {_digits(low / low_divisor, low_unit)}{low_unit}"
            f"-{_digits(high / high_divisor, high_unit)}{high_unit}")
