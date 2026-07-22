"""
DSI TerraMind Dashboard - Streamlit Web Application
=====================================================
Satellite-based export verification, traceability, and compliance monitoring
for coal and CPO exports.

Run with:
    streamlit run dsi_demo/app.py
"""
import os
import sys

import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dsi_demo.dsi_analysis import DSITerraMindAnalyzer, select_device
from dsi_demo.dsi_config import DSI_SITES, DSI_USE_CASES
from dsi_demo.tabs import (
    concession_compliance_tab,
    cpo_traceability_tab,
    export_verification_tab,
    port_stockpile_tab,
    supply_forecast_tab,
)

st.set_page_config(
    page_title="DSI TerraMind Export Verification",
    page_icon="\U0001f6f0",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session():
    if "analyzer" not in st.session_state:
        st.session_state.analyzer = None


init_session()

st.sidebar.title("DSI TerraMind Monitor")
st.sidebar.caption("Satellite-independent verification for coal & CPO exports")
model_size = st.sidebar.selectbox("Model size", ["tiny", "small", "base", "large"], index=2)
if st.sidebar.button("Load / Reload Model"):
    with st.spinner(f"Loading terramind_v1_{model_size}_generate..."):
        st.session_state.analyzer = DSITerraMindAnalyzer(model_size=model_size)
    st.sidebar.success(f"Model loaded on {select_device()}")

st.markdown('<div class="main-header">DSI TerraMind Export Verification</div>', unsafe_allow_html=True)
st.caption("Independent, satellite-based verification of coal and CPO exports for Indonesia's DSI")

tab_overview, tab_ev, tab_cpo, tab_port, tab_cc, tab_fc, tab_about = st.tabs(
    ["Overview", "Export Verification", "CPO Traceability", "Port & Stockpile",
     "Concession Compliance", "Supply Forecast", "About"]
)

with tab_overview:
    st.header("Overview")
    st.write("Sites covered by this demo:")
    st.table([
        {"Site": name, "Type": info["type"], "Region": info["region"], "Commodity": info["commodity"]}
        for name, info in DSI_SITES.items()
    ])
    st.write("Use cases:")
    for key, uc in DSI_USE_CASES.items():
        st.markdown(f"**{uc['name']}** ({uc['priority']}) — {uc['description']}")

analyzer = st.session_state.analyzer

with tab_ev:
    if analyzer is None:
        st.warning("Load a model from the sidebar first.")
    else:
        export_verification_tab.render(analyzer)

with tab_cpo:
    if analyzer is None:
        st.warning("Load a model from the sidebar first.")
    else:
        cpo_traceability_tab.render(analyzer)

with tab_port:
    if analyzer is None:
        st.warning("Load a model from the sidebar first.")
    else:
        port_stockpile_tab.render(analyzer)

with tab_cc:
    if analyzer is None:
        st.warning("Load a model from the sidebar first.")
    else:
        concession_compliance_tab.render(analyzer)

with tab_fc:
    supply_forecast_tab.render(analyzer)  # doesn't need the model, but keep signature consistent

with tab_about:
    st.header("About")
    st.write(
        "This demo cross-checks satellite observations against declared export "
        "data for Indonesia's coal and CPO sectors, using IBM/ESA's TerraMind "
        "Earth-observation foundation model. All site data is public/synthetic; "
        "no DSI-internal records are used."
    )
