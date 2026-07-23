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

# Must be set before any subprocess is spawned in this process (e.g. Streamlit's
# "Deploy" button shelling out to `git` for repo info). On macOS, once pyproj/GDAL
# (via geopandas/rasterio, needed for the site map and boundary rasterization) is
# loaded, PROJ's atfork cleanup handler touches macOS's os_log framework inside the
# forked child — unsafe before exec() replaces it, causing a SIGSEGV crash dialog
# ("Python quit unexpectedly") unrelated to model inference. This is the standard
# workaround for that class of "system framework used right after fork()" crash;
# safe here since the forked child immediately execs a separate `git` binary.
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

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
from dsi_demo.theme import (
    icon_header,
    inject_theme,
    make_favicon,
    notification,
    site_card,
    sites_map,
    use_case_card,
)

USE_CASE_ICONS = {
    "export_verification": "shield_check",
    "cpo_traceability": "leaf",
    "port_stockpile": "anchor",
    "concession_compliance": "shield",
    "supply_forecast": "trending_up",
}

st.set_page_config(
    page_title="DSI TerraMind Export Verification",
    page_icon=make_favicon(),
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()


def init_session():
    if "analyzer" not in st.session_state:
        st.session_state.analyzer = None


init_session()

with st.sidebar:
    st.markdown(
        '<h1 style="font-weight:300; font-size:1.4rem; margin-bottom:0;">DSI TerraMind Monitor</h1>',
        unsafe_allow_html=True,
    )
    st.caption("Satellite-independent verification for coal & CPO exports")
    model_size = st.selectbox("Model size", ["tiny", "small", "base", "large"], index=2)
    timesteps = st.slider(
        "Diffusion steps", min_value=2, max_value=20, value=6,
        help="TerraMind generates each modality through this many denoising steps. "
             "Bitemporal analyses run generation twice (T0 + T1), so total steps double. "
             "Lower = faster but lower fidelity; raise it if results look noisy.",
    )
    if st.button("Load / Reload Model", type="primary"):
        with st.spinner(f"Loading terramind_v1_{model_size}_generate..."):
            st.session_state.analyzer = DSITerraMindAnalyzer(model_size=model_size, timesteps=timesteps)
        device = select_device()
        notification("success", f"Model loaded on <strong>{device}</strong> &middot; {timesteps} diffusion steps")
        if device == "cpu":
            notification(
                "warning",
                "Running on <strong>CPU</strong> — no CUDA or MPS GPU detected. TerraMind's "
                "diffusion decoder is compute-heavy; expect each analysis to take several "
                "minutes rather than seconds. Lowering diffusion steps above will help.",
            )

icon_header("grid", "DSI TerraMind Export Verification",
            "Independent, satellite-based verification of coal and CPO exports for Indonesia's DSI")

tab_overview, tab_ev, tab_cpo, tab_port, tab_cc, tab_fc, tab_about = st.tabs(
    ["Overview", "Export Verification", "CPO Traceability", "Port & Stockpile",
     "Concession Compliance", "Supply Forecast", "About"]
)

with tab_overview:
    st.markdown("#### Site map")
    st.caption("Coal concessions (black), CPO estates (green), export ports (blue). Click a marker for details.")
    sites_map(DSI_SITES)

    st.markdown("#### Sites covered by this demo")
    site_cols = st.columns(3)
    for i, (name, info) in enumerate(DSI_SITES.items()):
        with site_cols[i % 3]:
            site_card(name, info["type"], info["region"], info["commodity"])
            st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    st.markdown("#### Use cases")
    uc_items = list(DSI_USE_CASES.items())
    for row_start in range(0, len(uc_items), 2):
        row = uc_items[row_start:row_start + 2]
        cols = st.columns(2)
        for col, (key, uc) in zip(cols, row):
            with col:
                use_case_card(USE_CASE_ICONS.get(key, "info"), uc["name"], uc["priority"], uc["description"])
                st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

analyzer = st.session_state.analyzer

with tab_ev:
    if analyzer is None:
        notification("warning", "Load a model from the sidebar first.")
    else:
        export_verification_tab.render(analyzer)

with tab_cpo:
    if analyzer is None:
        notification("warning", "Load a model from the sidebar first.")
    else:
        cpo_traceability_tab.render(analyzer)

with tab_port:
    if analyzer is None:
        notification("warning", "Load a model from the sidebar first.")
    else:
        port_stockpile_tab.render(analyzer)

with tab_cc:
    if analyzer is None:
        notification("warning", "Load a model from the sidebar first.")
    else:
        concession_compliance_tab.render(analyzer)

with tab_fc:
    supply_forecast_tab.render(analyzer)  # doesn't need the model, but keep signature consistent

with tab_about:
    icon_header("info", "About")
    st.write(
        "This demo cross-checks satellite observations against declared export "
        "data for Indonesia's coal and CPO sectors, using IBM/ESA's TerraMind "
        "Earth-observation foundation model. All site data is public/synthetic; "
        "no DSI-internal records are used."
    )
