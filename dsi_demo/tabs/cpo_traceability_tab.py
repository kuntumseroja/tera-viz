"""Streamlit tab: Deforestation-Free CPO Traceability."""
import streamlit as st

from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_analysis import lulc_to_rgb
from dsi_demo.dsi_config import DSI_SITES, EUDR_CUTOFF_DATE
from dsi_demo.theme import icon_header, notification


def render(analyzer):
    icon_header(
        "leaf",
        "Deforestation-Free CPO Traceability",
        f"Detects forest-to-plantation conversion inside an estate boundary since "
        f"the EUDR reference date ({EUDR_CUTOFF_DATE}), to certify deforestation-free supply.",
    )

    cpo_sites = {k: v for k, v in DSI_SITES.items() if v["type"] == "Oil Palm Estate"}
    site_name = st.selectbox("Estate", list(cpo_sites.keys()), key="cpo_site")

    if st.button("Run Traceability Check", key="cpo_run", type="primary"):
        with st.status("Running deforestation traceability check...", expanded=True) as status:
            def on_stage(label):
                status.update(label=label)
                st.write(label)

            on_stage("Loading bitemporal Sentinel-2 tiles...")
            t0_tensor, t1_tensor = load_bitemporal_tensors(site_name)
            mask = load_boundary_mask(site_name)
            result = analyzer.analyze_deforestation_risk(t0_tensor, t1_tensor, mask, on_stage=on_stage)
            status.update(label="Traceability check complete", state="complete", expanded=False)
        st.session_state["cpo_result"] = result

    result = st.session_state.get("cpo_result")
    if result:
        col1, col2, col3 = st.columns(3)
        col1.metric("Baseline forest", f"{result['baseline_forest_ha']:.2f} ha")
        col2.metric("Forest lost", f"{result['forest_loss_ha']:.2f} ha")
        col3.metric("Loss %", f"{result['forest_loss_pct']:.1f}%")

        if result["eudr_status"] == "NON_COMPLIANT":
            notification("error", "<strong>NON-COMPLIANT</strong>: forest loss detected within the estate boundary since baseline.")
        else:
            notification("success", "<strong>COMPLIANT</strong>: no forest loss detected within the estate boundary since baseline.")

        col_a, col_b = st.columns(2)
        col_a.image(lulc_to_rgb(result["lulc_baseline"]), caption="Baseline land cover", use_container_width=True)
        col_b.image(lulc_to_rgb(result["lulc_current"]), caption="Current land cover", use_container_width=True)
