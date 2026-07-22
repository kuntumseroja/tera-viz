"""Streamlit tab: National Supply Forecasting."""
import json
import os

import streamlit as st

from dsi_demo.forecast import build_supply_time_series, forecast_supply
from dsi_demo.theme import icon_header, notification

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "demo_data", "dsi")
EXPORT_DATA_PATH = os.path.join(DATA_DIR, "synthetic_export_data.json")

SERIES_LABELS = {
    "kideco_paser": "Kideco Coal Concession — footprint growth (ha/mo)",
    "adaro_tabalong": "Adaro Coal Concession — footprint growth (ha/mo)",
    "tarahan_terminal": "Tarahan Terminal — stockpile area (ha)",
}


@st.cache_data
def load_series_options():
    with open(EXPORT_DATA_PATH) as f:
        payload = json.load(f)
    series = {}
    series.update(payload.get("historical_monthly_footprint_ha", {}))
    series.update(payload.get("historical_monthly_stockpile_ha", {}))
    return series


def render(analyzer):
    icon_header("trending_up", "National Supply Forecasting")
    notification(
        "warning",
        "Illustrative only: no real DSI production history exists yet. This "
        "forecasts a synthetic historical series with a simple trend model. "
        "Swapping in real monthly production data requires no code change.",
    )

    series_data = load_series_options()
    slug = st.selectbox(
        "Series", list(series_data.keys()), format_func=lambda s: SERIES_LABELS.get(s, s), key="fc_series"
    )
    horizon = st.slider("Forecast horizon (months)", min_value=1, max_value=6, value=3, key="fc_horizon")

    if st.button("Run Forecast", key="fc_run", type="primary"):
        history = build_supply_time_series(series_data[slug])
        forecast = forecast_supply(history, horizon_months=horizon)
        st.session_state["fc_history"] = history
        st.session_state["fc_forecast"] = forecast

    history = st.session_state.get("fc_history")
    forecast = st.session_state.get("fc_forecast")
    if history and forecast:
        st.line_chart({"historical": history["values"] + [None] * horizon})
        col1, col2 = st.columns(2)
        col1.metric("Trend", f"{forecast['trend_slope']:+.2f} / month")
        col2.metric(f"+{horizon} month forecast", f"{forecast['forecast'][-1]:.2f}")
        st.write("Forecast values:", dict(zip(forecast["months"], forecast["forecast"])))
