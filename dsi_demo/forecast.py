"""
Lightweight supply-forecasting scaffold for DSI's national CPO/coal supply
outlook. Consumes TerraMind-derived footprint/stockpile time series (from the
Use Case 1 and Use Case 3 analysis functions) rather than raw imagery — this
module contains no imagery inference itself.

NOTE: no real DSI production history exists for this build (see plan scope).
forecast_supply() fits a simple trend model on whatever historical series
it's given; swapping in real monthly production data requires no code
change, only a different `history` argument.
"""
import numpy as np


def build_supply_time_series(monthly_records):
    """
    Aggregate a list of monthly observations into a sorted time series.

    Args:
        monthly_records: list of dicts, each {"month": "YYYY-MM", "value": float}

    Returns:
        dict with sorted "months" (list[str]) and "values" (list[float])
    """
    if not monthly_records:
        raise ValueError("monthly_records must not be empty")

    ordered = sorted(monthly_records, key=lambda r: r["month"])
    return {
        "months": [r["month"] for r in ordered],
        "values": [float(r["value"]) for r in ordered],
    }


def forecast_supply(history, horizon_months=3):
    """
    Simple linear-trend forecast.

    Args:
        history: dict as returned by build_supply_time_series (needs >= 3 points)
        horizon_months: number of future months to forecast

    Returns:
        dict with "months" (generic "+1".."+N" labels — synthetic data has no
        guaranteed calendar continuity), "forecast" (list[float]),
        "trend_slope" (float, value change per month)
    """
    values = history["values"]
    if len(values) < 3:
        raise ValueError("forecast_supply requires at least 3 historical points")

    x = np.arange(len(values))
    slope, intercept = np.polyfit(x, values, 1)

    forecast = []
    for h in range(1, horizon_months + 1):
        forecast.append(round(float(slope * (len(values) - 1 + h) + intercept), 2))

    return {
        "months": [f"+{h}" for h in range(1, horizon_months + 1)],
        "forecast": forecast,
        "trend_slope": round(float(slope), 3),
    }
