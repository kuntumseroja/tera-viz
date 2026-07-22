import pytest

from dsi_demo.forecast import build_supply_time_series, forecast_supply


def test_build_supply_time_series_sorts_by_month():
    records = [
        {"month": "2026-03", "value": 30.0},
        {"month": "2026-01", "value": 10.0},
        {"month": "2026-02", "value": 20.0},
    ]
    result = build_supply_time_series(records)
    assert result["months"] == ["2026-01", "2026-02", "2026-03"]
    assert result["values"] == [10.0, 20.0, 30.0]


def test_build_supply_time_series_rejects_empty():
    with pytest.raises(ValueError):
        build_supply_time_series([])


def test_forecast_supply_extrapolates_linear_trend():
    history = {"months": ["2026-01", "2026-02", "2026-03"], "values": [10.0, 20.0, 30.0]}
    result = forecast_supply(history, horizon_months=2)
    assert result["trend_slope"] == pytest.approx(10.0)
    assert result["forecast"] == [pytest.approx(40.0), pytest.approx(50.0)]
    assert result["months"] == ["+1", "+2"]


def test_forecast_supply_requires_minimum_history():
    with pytest.raises(ValueError):
        forecast_supply({"months": ["2026-01", "2026-02"], "values": [10.0, 20.0]})
