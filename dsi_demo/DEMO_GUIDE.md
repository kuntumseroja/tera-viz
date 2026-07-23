# DSI TerraMind Export Verification — Demo Guide

## What this demo does

Five satellite-based verification capabilities for Indonesia's DSI export-
governance body, built on TerraMind (IBM/ESA's Earth-observation foundation
model):

1. **Export Verification** — cross-checks declared export volumes against
   satellite-observed mining/clearing footprint growth.
2. **CPO Traceability** — detects forest-to-plantation conversion since an
   EUDR-style cutoff date, for deforestation-free certification.
3. **Port & Stockpile** — tracks stockpile area change at export terminals
   as an activity proxy (not vessel-level detection — see caveat below).
4. **Concession Compliance** — flags disturbance outside a licensed boundary,
   using SAR to see through cloud cover.
5. **Supply Forecast** — illustrative trend forecast on synthetic time series.

## Known limitations

- All site data is public/synthetic. No real DSI production, export, or
  boundary data is used. The synthetic 1.2km boundary polygons are much
  smaller than real concession footprints, so "disturbance outside boundary"
  percentages in this demo run higher than a real concession would show —
  swap in real boundary polygons before drawing conclusions from that metric.
- Port/stockpile monitoring is an area-based proxy — TerraMind's 10m
  resolution cannot resolve individual vessels or discrete stockpile piles.
- Supply forecasting has no real production history to fine-tune against yet.
- Yield factors (tonnes/hectare) in Export Verification are illustrative
  defaults, not commodity- or geology-specific calibrated values.
- Sentinel-1 GRD assets from the earth-search STAC catalog are raw,
  un-orthorectified rasters (GCP-georeferenced, no embedded CRS). The
  ingestion pipeline reprojects them via a GCP-based WarpedVRT — this is a
  reasonable approximation for a demo, not survey-grade orthorectification.

## Running locally

```bash
pip install -r deploy/hf-spaces-dsi/requirements.txt
python -m dsi_demo.generate_synthetic_dataset
python -m dsi_demo.download_dsi_data   # requires network access
streamlit run dsi_demo/app.py
```

### macOS: "Python quit unexpectedly" crash dialog

If you see a native macOS crash dialog rather than a normal Streamlit error,
it's not related to model inference. Streamlit's "Deploy" button shells out
to `git` (via `fork()`+`exec()`) to check repo info; once pyproj/GDAL is
loaded (needed for the site map and boundary rasterization), PROJ's atfork
cleanup handler touches macOS's `os_log` framework inside the forked child —
unsafe before `exec()` replaces it, causing a `SIGSEGV`. `dsi_demo/app.py`
sets `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` to work around this, and
`.streamlit/config.toml` hides the Deploy button entirely (unused here since
deployment goes through the HF Spaces GitHub Action). If you still hit this
running some other entrypoint, apply the same fix there.

## Proposed next steps

1. Replace synthetic boundaries/export volumes with real DSI concession,
   estate, and port data once available.
2. Calibrate yield factors per commodity/geology with DSI's domain experts.
3. Fine-tune a TerraMind regression head on real monthly production data for
   Supply Forecasting (Task 17's scaffold accepts this with no code change).
4. Integrate a very-high-resolution imagery source (Planet/Maxar) for actual
   vessel-level detection in Port & Stockpile monitoring.
5. Expand `DSI_SITES` coverage to DSI's full concession/estate/port registry.
