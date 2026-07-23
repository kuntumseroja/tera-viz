"""Streamlit tab: Port, Stockpile & Vessel Monitoring."""
import streamlit as st

from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_config import DSI_SITES
from dsi_demo.theme import icon_header, imagery_panel, notification


def render(analyzer):
    icon_header("anchor", "Port, Stockpile & Vessel Monitoring")
    notification(
        "info",
        "TerraMind's 10m resolution cannot resolve individual vessels or discrete "
        "stockpile piles. This tab shows an <strong>area-based proxy</strong> — bare-ground "
        "footprint change within the port boundary — not vessel-level detection. "
        "Full vessel tracking would need a very-high-resolution source (Planet, "
        "Maxar) layered on top.",
    )

    port_sites = {k: v for k, v in DSI_SITES.items() if v["type"] == "Coal Export Port"}
    site_name = st.selectbox("Port", list(port_sites.keys()), key="port_site")

    if st.button("Run Stockpile Analysis", key="port_run", type="primary"):
        with st.status("Running stockpile analysis...", expanded=True) as status:
            def on_stage(label):
                status.update(label=label)
                st.write(label)

            on_stage("Loading bitemporal Sentinel-2 tiles...")
            t0_tensor, t1_tensor = load_bitemporal_tensors(site_name)
            mask = load_boundary_mask(site_name)
            result = analyzer.analyze_stockpile_activity(t0_tensor, t1_tensor, mask, on_stage=on_stage)
            status.update(label="Stockpile analysis complete", state="complete", expanded=False)
        st.session_state["port_result"] = result

    result = st.session_state.get("port_result")
    if result:
        col1, col2, col3 = st.columns(3)
        col1.metric("Stockpile area (T0)", f"{result['area_t0_ha']:.2f} ha")
        col2.metric("Stockpile area (T1)", f"{result['area_t1_ha']:.2f} ha")
        col3.metric("Change", f"{result['delta_ha']:+.2f} ha ({result['delta_pct']:+.1f}%)")
        st.markdown(f"**Activity signal:** {result['activity']}")

        imagery_panel([
            ("T0, baseline", result["s2_t0"], result["lulc_t0"]),
            ("T1, current", result["s2_t1"], result["lulc_t1"]),
        ])
