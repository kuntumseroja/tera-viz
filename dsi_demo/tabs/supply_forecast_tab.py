"""Streamlit tab: National Supply Forecasting."""
import json
import os

import altair as alt
import pandas as pd
import streamlit as st

from dsi_demo.forecast import build_supply_time_series, forecast_supply
from dsi_demo.theme import COLORS, icon_header, notification

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "demo_data", "dsi")
EXPORT_DATA_PATH = os.path.join(DATA_DIR, "synthetic_export_data.json")

SERIES_LABELS = {
    "kideco_paser": "Kideco Coal Concession — footprint growth (ha/mo)",
    "adaro_tabalong": "Adaro Coal Concession — footprint growth (ha/mo)",
    "tarahan_terminal": "Tarahan Terminal — stockpile area (ha)",
}


def _forecast_chart(history, forecast):
    """Altair chart: solid historical series joined to a dashed forecast
    series (same color family, lighter for the projection) with tooltips."""
    hist_df = pd.DataFrame({
        "period": history["months"], "value": history["values"], "series": "Historical",
    })
    # Prepend the last historical point so the forecast line visually
    # connects instead of starting from a gap.
    forecast_periods = [history["months"][-1]] + forecast["months"]
    forecast_values = [history["values"][-1]] + forecast["forecast"]
    forecast_df = pd.DataFrame({
        "period": forecast_periods, "value": forecast_values, "series": "Forecast",
    })
    chart_df = pd.concat([hist_df, forecast_df], ignore_index=True)
    sort_order = history["months"] + forecast["months"]

    chart = (
        alt.Chart(chart_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("period:N", sort=sort_order, title=None, axis=alt.Axis(labelAngle=-40)),
            y=alt.Y("value:Q", title=None),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(domain=["Historical", "Forecast"],
                                 range=[COLORS["blue_60"], COLORS["blue_40"]]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "series:N",
                scale=alt.Scale(domain=["Historical", "Forecast"], range=[[1, 0], [6, 4]]),
                legend=None,
            ),
            tooltip=[alt.Tooltip("period:N", title="Month"),
                     alt.Tooltip("value:Q", title="Value", format=".2f"),
                     alt.Tooltip("series:N", title="Series")],
        )
        .properties(height=300)
        .configure_axis(grid=False, domainColor=COLORS["gray_30"], labelColor=COLORS["gray_70"])
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, use_container_width=True)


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
        _forecast_chart(history, forecast)
        col1, col2 = st.columns(2)
        col1.metric("Trend", f"{forecast['trend_slope']:+.2f} / month")
        col2.metric(f"+{horizon} month forecast", f"{forecast['forecast'][-1]:.2f}")
        st.write("Forecast values:", dict(zip(forecast["months"], forecast["forecast"])))
