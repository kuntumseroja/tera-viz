"""Streamlit tab: Concession Compliance & Illegal-Activity Detection."""
import streamlit as st

from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_analysis import lulc_to_rgb
from dsi_demo.dsi_config import DSI_SITES
from dsi_demo.theme import icon_header, notification


def render(analyzer):
    icon_header(
        "shield",
        "Concession Compliance & Illegal-Activity Detection",
        "Flags disturbance outside a licensed concession or estate boundary. "
        "TerraMind's Sentinel-1 SAR support lets this run through cloud cover, "
        "which matters in Indonesia where optical imagery is often unusable for months.",
    )

    compliance_sites = {
        k: v for k, v in DSI_SITES.items()
        if v["type"] in ("Coal Mining Concession", "Oil Palm Estate")
    }
    site_name = st.selectbox("Concession / Estate", list(compliance_sites.keys()), key="cc_site")

    if st.button("Run Compliance Check", key="cc_run", type="primary"):
        with st.status("Running compliance check...", expanded=True) as status:
            def on_stage(label):
                status.update(label=label)
                st.write(label)

            on_stage("Loading current Sentinel-2 tile...")
            _, t1_tensor = load_bitemporal_tensors(site_name)
            mask = load_boundary_mask(site_name)
            result = analyzer.analyze_concession_compliance(t1_tensor, mask, on_stage=on_stage)
            status.update(label="Compliance check complete", state="complete", expanded=False)
        st.session_state["cc_result"] = result

    result = st.session_state.get("cc_result")
    if result:
        col1, col2, col3 = st.columns(3)
        col1.metric("Disturbance inside boundary", f"{result['inside_ha']:.2f} ha")
        col2.metric("Disturbance outside boundary", f"{result['outside_ha']:.2f} ha")
        col3.metric("Risk category", result["risk_category"])

        if result["outside_ha"] > 0:
            notification(
                "error",
                f"<strong>EXCURSION DETECTED</strong>: {result['outside_ha']:.2f} ha of disturbed land "
                f"({result['outside_pct']:.1f}% of total disturbance) falls outside the "
                f"licensed boundary.",
            )
        else:
            notification("success", "No disturbance detected outside the licensed boundary.")

        st.image(lulc_to_rgb(result["lulc_current"]), caption="Current land cover", use_container_width=True)
