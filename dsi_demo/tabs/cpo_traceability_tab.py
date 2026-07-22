"""Streamlit tab: Deforestation-Free CPO Traceability."""
import streamlit as st

from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_analysis import lulc_to_rgb
from dsi_demo.dsi_config import DSI_SITES, EUDR_CUTOFF_DATE


def render(analyzer):
    st.header("Deforestation-Free CPO Traceability")
    st.caption(
        f"Detects forest-to-plantation conversion inside an estate boundary since "
        f"the EUDR reference date ({EUDR_CUTOFF_DATE}), to certify deforestation-free supply."
    )

    cpo_sites = {k: v for k, v in DSI_SITES.items() if v["type"] == "Oil Palm Estate"}
    site_name = st.selectbox("Estate", list(cpo_sites.keys()), key="cpo_site")

    if st.button("Run Traceability Check", key="cpo_run"):
        with st.spinner("Generating baseline vs. current land-cover classification..."):
            t0_tensor, t1_tensor = load_bitemporal_tensors(site_name)
            mask = load_boundary_mask(site_name)
            result = analyzer.analyze_deforestation_risk(t0_tensor, t1_tensor, mask)
        st.session_state["cpo_result"] = result

    result = st.session_state.get("cpo_result")
    if result:
        col1, col2, col3 = st.columns(3)
        col1.metric("Baseline forest", f"{result['baseline_forest_ha']:.2f} ha")
        col2.metric("Forest lost", f"{result['forest_loss_ha']:.2f} ha")
        col3.metric("Loss %", f"{result['forest_loss_pct']:.1f}%")

        if result["eudr_status"] == "NON_COMPLIANT":
            st.error("NON-COMPLIANT: forest loss detected within the estate boundary since baseline.")
        else:
            st.success("COMPLIANT: no forest loss detected within the estate boundary since baseline.")

        col_a, col_b = st.columns(2)
        col_a.image(lulc_to_rgb(result["lulc_baseline"]), caption="Baseline land cover", use_container_width=True)
        col_b.image(lulc_to_rgb(result["lulc_current"]), caption="Current land cover", use_container_width=True)
