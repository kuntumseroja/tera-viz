"""Streamlit tab: Independent Production & Export Verification."""
import numpy as np
import streamlit as st

from dsi_demo.data_loader import load_bitemporal_tensors
from dsi_demo.dsi_analysis import lulc_to_rgb
from dsi_demo.dsi_config import DSI_SITES
from dsi_demo.theme import icon_header, imagery_panel, notification


def render(analyzer):
    icon_header(
        "shield_check",
        "Independent Production & Export Verification",
        "Cross-checks declared export volume against satellite-observed mining/"
        "clearing footprint growth between two dates. Turns self-reported export "
        "paperwork into an independently verifiable claim.",
    )

    coal_sites = {k: v for k, v in DSI_SITES.items() if v["type"] == "Coal Mining Concession"}
    site_name = st.selectbox("Concession", list(coal_sites.keys()), key="ev_site")
    declared_volume = st.number_input(
        "Declared export volume (tonnes, for this period)",
        min_value=0.0, value=50000.0, step=1000.0, key="ev_declared",
    )
    yield_factor = st.slider(
        "Assumed yield factor (tonnes / hectare disturbed)",
        min_value=100, max_value=5000, value=1200, key="ev_yield",
    )

    if st.button("Run Verification", key="ev_run", type="primary"):
        with st.status("Running export verification...", expanded=True) as status:
            def on_stage(label):
                status.update(label=label)
                st.write(label)

            on_stage("Loading bitemporal Sentinel-2 tiles...")
            t0_tensor, t1_tensor = load_bitemporal_tensors(site_name)
            result = analyzer.analyze_export_plausibility(
                t0_tensor, t1_tensor, declared_volume, yield_factor, on_stage=on_stage
            )
            status.update(label="Verification complete", state="complete", expanded=False)
        st.session_state["ev_result"] = result

    result = st.session_state.get("ev_result")
    if result:
        col1, col2, col3 = st.columns(3)
        col1.metric("Footprint growth", f"{result['footprint_growth_ha']:.2f} ha")
        col2.metric("Estimated production", f"{result['estimated_volume_tonnes']:,.0f} t")
        col3.metric("Declared vs. estimated", f"{result['discrepancy_pct']:+.1f}%")

        if result["flagged"]:
            notification(
                "error",
                f"<strong>FLAGGED</strong>: declared volume differs from satellite-estimated "
                f"production by {result['discrepancy_pct']:+.1f}%, exceeding the review threshold. "
                f"Recommend manual audit.",
            )
        else:
            notification("success", "Declared volume is plausible given observed footprint growth.")

        imagery_panel([
            ("T0, baseline", result["s2_t0"], result["lulc_t0"]),
            ("T1, current", result["s2_t1"], result["lulc_t1"]),
        ])

        disturbance_viz = result["new_disturbance_mask"].astype(np.uint8) * 8
        st.image(
            lulc_to_rgb(disturbance_viz),
            caption="Derived: newly disturbed area (T0 -> T1) highlighted in Bare Ground color",
            use_container_width=True,
        )
