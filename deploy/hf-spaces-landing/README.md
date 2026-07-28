---
title: TerraMind Geospatial Demos
emoji: 🛰️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# TerraMind Geospatial Demos — Landing Page

A single static page presenting the three TerraMind-based Earth observation
demos built for Danantara Sumber Daya Indonesia (DSI), as a progression:

1. **PLN / TerraGrid** — a grid-monitoring proof of concept (Streamlit app)
   at [terancammuda/terajana-demo](https://huggingface.co/spaces/terancammuda/terajana-demo).
2. **DSI Export Governance** — an export-governance analysis tool
   (Streamlit app) at [kuntumseroja/dsi-terramind-demo](https://huggingface.co/spaces/kuntumseroja/dsi-terramind-demo).
3. **DSI Geospatial Risk Command Center** — a command-center wall display
   (static, no server) at [kuntumseroja/dsi-command-center](https://huggingface.co/spaces/kuntumseroja/dsi-command-center).

This page itself has no backend and no build step: `index.html`, `styles.css`,
and `tokens.css` are hand-written, and `images/` holds three small PNGs
copied from `dsi_command_center/wall/data/tiles/` (real Sentinel-2 optical
imagery and a TerraMind land-cover classification, before/after, for one of
the Command Center's monitored coal sites). No CDN, web font, or other
remote request is used — the page must render identically offline.

See each linked Space (and the `DEMO_GUIDE.md` in its source directory) for
that demo's full scope, assumptions, and known limitations.
