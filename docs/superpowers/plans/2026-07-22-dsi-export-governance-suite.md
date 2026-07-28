# DSI Export Governance Satellite Verification Suite — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `dsi_demo/`, a TerraMind-powered Streamlit dashboard for Indonesia's DSI export-governance body covering five independent-verification use cases over coal and CPO exports — production/export fraud verification, deforestation-free CPO traceability, port/stockpile monitoring, concession compliance & illegal-mining detection, and national supply forecasting — deployed to Hugging Face Spaces the same way as the existing `pln_demo/`.

**Architecture:** Mirror `pln_demo`'s proven pattern (STAC imagery ingestion → TerraMind analyzer wrapper → Streamlit dashboard → HF Spaces Docker deploy), but add three capabilities `pln_demo` lacks and every DSI use case needs: (1) a **generic bitemporal LULC change-detection module** (`change_detection.py`), (2) a **generalized composite risk-scoring module** ported from the unmerged `feature/terragrid-challenge` branch's `terragrid/iri.py` weighted-fusion pattern (`composite_score.py`), and (3) **real Sentinel-1 SAR ingestion** (`sar_ingest.py`) — `pln_demo` only ever *generates* SAR from optical via TerraMind, never pulls a real S1 scene, which defeats the cloud-penetrating value proposition DSI needs. Each use case is then a thin, independently-testable pure scoring function plus a `DSITerraMindAnalyzer` wrapper method plus a Streamlit tab module, all composed into one `dsi_demo/app.py`. Per the confirmed scope: all data is public/synthetic (no real DSI data assumed), and the deliverable is a pitch-style demo (Streamlit + HF Spaces), not a backend API service.

**Tech Stack:** Python 3.12, `terratorch` 1.1 (TerraMind model registry), `torch`/`torchvision`, `rasterio`, `geopandas`/`shapely` (new — for boundary polygons), `pystac-client` (Element84 `earth-search` STAC catalog), `scipy` (new — `distance_transform_edt`, already used by the unmerged `terragrid/iri.py`), `streamlit`, `pytest` (new — no test suite exists in this repo today).

---

## Scope note

This plan covers all 5 use cases as one integrated app, per your confirmed answers: single app, public/synthetic placeholder data, Streamlit + HF Spaces demo only (no FastAPI backend). Use case 3 (port/stockpile) is explicitly scoped as an **area-based proxy** using Sentinel-2/LULC — TerraMind's 10m resolution cannot resolve individual vessels or discrete stockpile piles; this is called out in the code and UI copy rather than glossed over. Use case 5 (forecasting) is a **scaffold operating on synthetic historical time series** — no real DSI production data exists to fine-tune against yet; swapping in real data later requires no code change, only a different input series.

## File Structure

```
dsi_demo/
  __init__.py
  dsi_config.py              # DSI_SITES, DSI_USE_CASES, LULC classes, slugs, constants
  geo_utils.py                # latlon_to_utm() — shared by downloader + synthetic data gen
  change_detection.py         # generic bitemporal LULC diff utilities (pure, tested)
  composite_score.py          # generalized weighted risk fusion, ported from terragrid/iri.py (pure, tested)
  boundary_utils.py           # GeoJSON polygon -> raster mask (pure, tested)
  dsi_analysis.py             # DSITerraMindAnalyzer + pure _score_* functions + viz helpers
  data_loader.py              # loads bitemporal GeoTIFF tensors + boundary masks for a site
  sar_ingest.py                # real Sentinel-1 GRD STAC downloader
  download_dsi_data.py        # bitemporal Sentinel-2 downloader for DSI_SITES
  generate_synthetic_dataset.py  # synthetic boundary GeoJSONs + export volumes + history
  forecast.py                  # build_supply_time_series(), forecast_supply() (pure, tested)
  app.py                        # Streamlit entrypoint: Overview + 5 use-case tabs + About
  tabs/
    __init__.py
    export_verification_tab.py
    cpo_traceability_tab.py
    port_stockpile_tab.py
    concession_compliance_tab.py
    supply_forecast_tab.py
  boundaries/
    coal_concessions.geojson
    cpo_estates.geojson
    ports.geojson
  tests/
    __init__.py
    test_change_detection.py
    test_composite_score.py
    test_boundary_utils.py
    test_dsi_analysis.py
    test_forecast.py

demo_data/dsi/                 # downloaded GeoTIFFs + synthetic_export_data.json (gitignored large files)
deploy/hf-spaces-dsi/          # Dockerfile, requirements.txt, .streamlit/config.toml, README.md
.github/workflows/deploy-hf-spaces-dsi.yml
```

`dsi_demo/` is intentionally self-contained (does not import from `pln_demo/`) so the two demos can be deployed as independent HF Spaces, matching how `pln_analysis.py` itself avoids importing shared code ("inline, avoids import issues").

---

## Sprint 0 — Shared Foundation

### Task 1: DSI domain configuration

**Files:**
- Create: `dsi_demo/__init__.py`
- Create: `dsi_demo/dsi_config.py`

- [ ] **Step 1: Create the package init**

```python
# dsi_demo/__init__.py
```

- [ ] **Step 2: Write `dsi_config.py`**

```python
"""
DSI (export governance) domain configuration — coal mining concessions, CPO
(crude palm oil) estates, coal export ports, and use-case metadata for
TerraMind satellite verification.

All coordinates are public/approximate reference points for known Indonesian
coal and palm-oil regions, used as demo stand-ins. No DSI-internal data.
"""

PIXEL_AREA_HA = 0.01  # one Sentinel-2 10m pixel = 100 m^2 = 0.01 ha

DSI_SITES = {
    "Kideco Coal Concession (Paser)": {
        "lon": 116.1500, "lat": -1.6333,
        "type": "Coal Mining Concession",
        "commodity": "coal",
        "region": "East Kalimantan",
        "description": "Major open-pit thermal coal concession in the Paser coalfield.",
    },
    "Adaro Coal Concession (Tabalong)": {
        "lon": 115.4667, "lat": -2.1833,
        "type": "Coal Mining Concession",
        "commodity": "coal",
        "region": "South Kalimantan",
        "description": "Large-scale open-pit coal mining concession on the Barito river.",
    },
    "Rokan Hulu CPO Estate": {
        "lon": 100.7833, "lat": 0.9833,
        "type": "Oil Palm Estate",
        "commodity": "cpo",
        "region": "Riau",
        "description": "Established oil palm plantation estate adjacent to peat forest.",
    },
    "Kotawaringin CPO Estate": {
        "lon": 111.6667, "lat": -2.6500,
        "type": "Oil Palm Estate",
        "commodity": "cpo",
        "region": "Central Kalimantan",
        "description": "Oil palm estate bordering protected peat-swamp forest, EUDR-sensitive.",
    },
    "Tarahan Coal Export Terminal": {
        "lon": 105.3167, "lat": -5.5333,
        "type": "Coal Export Port",
        "commodity": "coal",
        "region": "Lampung",
        "description": "Major coal stockpile and vessel-loading terminal serving South Sumatra mines.",
    },
}

# Maps each DSI_SITES key to a filesystem/GeoJSON-safe slug. Used consistently
# by data_loader.py, download_dsi_data.py, sar_ingest.py, and
# generate_synthetic_dataset.py so file names and GeoJSON "id" properties
# always agree.
DSI_SITE_SLUGS = {
    "Kideco Coal Concession (Paser)": "kideco_paser",
    "Adaro Coal Concession (Tabalong)": "adaro_tabalong",
    "Rokan Hulu CPO Estate": "rokan_hulu",
    "Kotawaringin CPO Estate": "kotawaringin",
    "Tarahan Coal Export Terminal": "tarahan_terminal",
}

DSI_USE_CASES = {
    "export_verification": {
        "name": "Independent Production & Export Verification",
        "description": (
            "Cross-check declared export volumes against satellite-observed "
            "mining/clearing footprint growth to flag under- or over-declaration."
        ),
        "modalities_in": ["S2L2A"],
        "modalities_out": ["LULC"],
        "priority": "HIGH",
        "commodities": ["coal", "cpo"],
    },
    "cpo_traceability": {
        "name": "Deforestation-Free CPO Traceability",
        "description": (
            "Detect forest-to-plantation conversion inside an estate boundary since "
            "an EUDR-style cutoff date, to certify deforestation-free CPO supply."
        ),
        "modalities_in": ["S2L2A"],
        "modalities_out": ["LULC"],
        "priority": "HIGH",
        "commodities": ["cpo"],
    },
    "port_stockpile": {
        "name": "Port, Stockpile & Vessel Monitoring",
        "description": (
            "Track coal stockpile footprint changes at export terminals as a proxy "
            "for loading/shipment activity. NOTE: TerraMind's 10m resolution cannot "
            "resolve individual vessels — this is an area-based proxy, not vessel detection."
        ),
        "modalities_in": ["S2L2A"],
        "modalities_out": ["LULC"],
        "priority": "MEDIUM",
        "commodities": ["coal"],
    },
    "concession_compliance": {
        "name": "Concession Compliance & Illegal-Activity Detection",
        "description": (
            "Detect disturbance outside a licensed concession/estate boundary, using "
            "SAR to see through cloud cover for continuous monitoring."
        ),
        "modalities_in": ["S2L2A"],
        "modalities_out": ["LULC", "S1GRD"],
        "priority": "HIGH",
        "commodities": ["coal", "cpo"],
    },
    "supply_forecast": {
        "name": "National Supply Forecasting",
        "description": (
            "Forecast near-term coal/CPO supply trends from aggregated footprint "
            "and stockpile time series. Illustrative only until fine-tuned on real "
            "DSI production data."
        ),
        "modalities_in": [],
        "modalities_out": [],
        "priority": "LOW",
        "commodities": ["coal", "cpo"],
    },
}

LULC_CLASSES = {
    0: "No Data", 1: "Water", 2: "Trees", 3: "Grass", 4: "Flooded Vegetation",
    5: "Crops", 6: "Scrub/Shrub", 7: "Built Area", 8: "Bare Ground", 9: "Snow/Ice",
}

# ESA WorldCover has no dedicated mining/clearing class, so bare ground, built
# area, and scrub stand in as a "disturbed footprint" proxy for active
# extraction or land clearing.
DISTURBANCE_CLASSES = {6, 7, 8}

FOREST_CLASS = 2  # "Trees" — baseline class for deforestation detection

EUDR_CUTOFF_DATE = "2020-12-31"  # EU Deforestation Regulation reference date
```

- [ ] **Step 3: Verify it imports cleanly**

Run: `python -c "from dsi_demo.dsi_config import DSI_SITES, DSI_USE_CASES, DSI_SITE_SLUGS; print(len(DSI_SITES), len(DSI_USE_CASES))"`
Expected: `5 5` (no errors)

- [ ] **Step 4: Commit**

```bash
git add dsi_demo/__init__.py dsi_demo/dsi_config.py
git commit -m "feat(dsi): add DSI domain configuration"
```

---

### Task 2: Bitemporal change-detection utilities

**Files:**
- Create: `dsi_demo/change_detection.py`
- Test: `dsi_demo/tests/__init__.py`, `dsi_demo/tests/test_change_detection.py`

This module is generic (no DSI-specific class semantics baked in — callers pass which LULC classes to treat as "disturbance" or "forest") so it stays reusable and independently testable.

- [ ] **Step 1: Create the test package init**

```python
# dsi_demo/tests/__init__.py
```

- [ ] **Step 2: Write the failing tests**

```python
# dsi_demo/tests/test_change_detection.py
import numpy as np
import pytest

from dsi_demo.change_detection import (
    compute_footprint_growth,
    compute_forest_loss,
    compute_class_area_delta,
)


def test_compute_footprint_growth_detects_new_disturbance():
    lulc_t0 = np.full((10, 10), 2, dtype=np.int64)  # all Trees
    lulc_t1 = lulc_t0.copy()
    lulc_t1[0:5, 0:10] = 8  # half converted to Bare Ground

    result = compute_footprint_growth(lulc_t0, lulc_t1, pixel_area_ha=0.01, disturbance_classes={8})

    assert result["baseline_disturbed_ha"] == 0.0
    assert result["current_disturbed_ha"] == pytest.approx(0.5)
    assert result["growth_ha"] == pytest.approx(0.5)
    assert result["growth_pct"] == 100.0
    assert result["new_disturbance_mask"].sum() == 50


def test_compute_footprint_growth_zero_baseline_zero_growth():
    lulc = np.zeros((5, 5), dtype=np.int64)
    result = compute_footprint_growth(lulc, lulc, pixel_area_ha=0.01, disturbance_classes={8})
    assert result["growth_ha"] == 0.0
    assert result["growth_pct"] == 0.0


def test_compute_footprint_growth_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_footprint_growth(np.zeros((5, 5)), np.zeros((4, 4)), 0.01, {8})


def test_compute_forest_loss_detects_conversion():
    baseline = np.full((10, 10), 2, dtype=np.int64)  # all Trees
    current = baseline.copy()
    current[0:2, 0:10] = 8  # 20 px converted away from Trees

    result = compute_forest_loss(baseline, current, pixel_area_ha=0.01, forest_class=2)

    assert result["baseline_forest_ha"] == pytest.approx(1.0)
    assert result["current_forest_ha"] == pytest.approx(0.8)
    assert result["forest_loss_ha"] == pytest.approx(0.2)
    assert result["forest_loss_pct"] == 20.0
    assert result["deforestation_mask"].sum() == 20


def test_compute_forest_loss_no_baseline_forest_is_compliant():
    lulc = np.full((5, 5), 8, dtype=np.int64)
    result = compute_forest_loss(lulc, lulc, pixel_area_ha=0.01, forest_class=2)
    assert result["baseline_forest_ha"] == 0.0
    assert result["forest_loss_ha"] == 0.0
    assert result["forest_loss_pct"] == 0.0


def test_compute_class_area_delta_accumulation():
    lulc_t0 = np.zeros((10, 10), dtype=np.int64)
    lulc_t0[0:3, :] = 8  # 30 px Bare Ground at T0
    lulc_t1 = np.zeros((10, 10), dtype=np.int64)
    lulc_t1[0:5, :] = 8  # 50 px Bare Ground at T1

    result = compute_class_area_delta(lulc_t0, lulc_t1, class_id=8, pixel_area_ha=0.01)
    assert result["area_t0_ha"] == pytest.approx(0.3)
    assert result["area_t1_ha"] == pytest.approx(0.5)
    assert result["delta_ha"] == pytest.approx(0.2)
    assert result["delta_pct"] == pytest.approx(66.7, abs=0.1)


def test_compute_class_area_delta_with_region_mask():
    lulc_t0 = np.full((10, 10), 8, dtype=np.int64)
    lulc_t1 = np.zeros((10, 10), dtype=np.int64)  # cleared everywhere
    region_mask = np.zeros((10, 10), dtype=bool)
    region_mask[0:5, 0:5] = True  # only look at top-left 25 pixels

    result = compute_class_area_delta(
        lulc_t0, lulc_t1, class_id=8, pixel_area_ha=0.01, region_mask=region_mask
    )
    assert result["area_t0_ha"] == pytest.approx(0.25)
    assert result["area_t1_ha"] == 0.0
    assert result["delta_ha"] == pytest.approx(-0.25)
    assert result["delta_pct"] == -100.0
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest dsi_demo/tests/test_change_detection.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dsi_demo.change_detection'`

- [ ] **Step 4: Implement `change_detection.py`**

```python
"""
Generic bitemporal LULC change-detection utilities. No DSI-specific class
semantics are hardcoded here — callers (dsi_analysis.py) supply which LULC
class IDs represent "disturbance" or "forest" for their use case.
"""
import numpy as np


def compute_footprint_growth(lulc_t0, lulc_t1, pixel_area_ha, disturbance_classes):
    """
    Compare two co-registered LULC classifications and compute how much new
    "disturbed" footprint (e.g. mining/clearing) appeared between T0 and T1.

    Args:
        lulc_t0: 2D array of LULC class IDs at the baseline date
        lulc_t1: 2D array of LULC class IDs at the current date (same shape)
        pixel_area_ha: area of one pixel in hectares
        disturbance_classes: set/iterable of LULC class IDs counted as "disturbed"

    Returns:
        dict with baseline_disturbed_ha, current_disturbed_ha, growth_ha,
        growth_pct, and new_disturbance_mask (2D bool array of newly-disturbed pixels)
    """
    if lulc_t0.shape != lulc_t1.shape:
        raise ValueError(f"LULC shape mismatch: t0={lulc_t0.shape} t1={lulc_t1.shape}")

    classes = list(disturbance_classes)
    t0_disturbed = np.isin(lulc_t0, classes)
    t1_disturbed = np.isin(lulc_t1, classes)

    baseline_ha = float(np.sum(t0_disturbed) * pixel_area_ha)
    current_ha = float(np.sum(t1_disturbed) * pixel_area_ha)
    new_disturbance_mask = t1_disturbed & ~t0_disturbed
    growth_ha = float(np.sum(new_disturbance_mask) * pixel_area_ha)

    if baseline_ha > 0:
        growth_pct = round(growth_ha / baseline_ha * 100, 1)
    else:
        growth_pct = 100.0 if growth_ha > 0 else 0.0

    return {
        "baseline_disturbed_ha": round(baseline_ha, 2),
        "current_disturbed_ha": round(current_ha, 2),
        "growth_ha": round(growth_ha, 2),
        "growth_pct": growth_pct,
        "new_disturbance_mask": new_disturbance_mask,
    }


def compute_forest_loss(lulc_baseline, lulc_current, pixel_area_ha, forest_class):
    """
    Compute forest-to-non-forest conversion between a fixed baseline (e.g. an
    EUDR cutoff date) and the current classification.

    Returns:
        dict with baseline_forest_ha, current_forest_ha, forest_loss_ha,
        forest_loss_pct, deforestation_mask (2D bool array)
    """
    if lulc_baseline.shape != lulc_current.shape:
        raise ValueError(
            f"LULC shape mismatch: baseline={lulc_baseline.shape} current={lulc_current.shape}"
        )

    was_forest = lulc_baseline == forest_class
    is_forest_now = lulc_current == forest_class

    baseline_forest_ha = float(np.sum(was_forest) * pixel_area_ha)
    current_forest_ha = float(np.sum(is_forest_now) * pixel_area_ha)
    deforestation_mask = was_forest & ~is_forest_now
    loss_ha = float(np.sum(deforestation_mask) * pixel_area_ha)
    loss_pct = round(loss_ha / baseline_forest_ha * 100, 1) if baseline_forest_ha > 0 else 0.0

    return {
        "baseline_forest_ha": round(baseline_forest_ha, 2),
        "current_forest_ha": round(current_forest_ha, 2),
        "forest_loss_ha": round(loss_ha, 2),
        "forest_loss_pct": loss_pct,
        "deforestation_mask": deforestation_mask,
    }


def compute_class_area_delta(lulc_t0, lulc_t1, class_id, pixel_area_ha, region_mask=None):
    """
    Compute the change in area of a single LULC class between two dates,
    optionally restricted to a region mask (e.g. a port/stockyard boundary).
    Positive delta = accumulation, negative = depletion.
    """
    if lulc_t0.shape != lulc_t1.shape:
        raise ValueError(f"LULC shape mismatch: t0={lulc_t0.shape} t1={lulc_t1.shape}")

    t0_mask = lulc_t0 == class_id
    t1_mask = lulc_t1 == class_id
    if region_mask is not None:
        t0_mask = t0_mask & region_mask
        t1_mask = t1_mask & region_mask

    area_t0 = float(np.sum(t0_mask) * pixel_area_ha)
    area_t1 = float(np.sum(t1_mask) * pixel_area_ha)
    delta_ha = round(area_t1 - area_t0, 2)
    delta_pct = round(delta_ha / area_t0 * 100, 1) if area_t0 > 0 else (100.0 if delta_ha > 0 else 0.0)

    return {
        "area_t0_ha": round(area_t0, 2),
        "area_t1_ha": round(area_t1, 2),
        "delta_ha": delta_ha,
        "delta_pct": delta_pct,
    }
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest dsi_demo/tests/test_change_detection.py -v`
Expected: 7 passed

- [ ] **Step 6: Commit**

```bash
git add dsi_demo/change_detection.py dsi_demo/tests/__init__.py dsi_demo/tests/test_change_detection.py
git commit -m "feat(dsi): add bitemporal LULC change-detection utilities"
```

---

### Task 3: Composite risk-scoring utilities

**Files:**
- Create: `dsi_demo/composite_score.py`
- Test: `dsi_demo/tests/test_composite_score.py`

Ported and generalized from the unmerged `feature/terragrid-challenge` branch's `terragrid/iri.py` — same distance-transform-based pressure scoring and active-weight renormalization pattern, generalized from "vegetation/flood/terrain/encroachment" to any named component.

- [ ] **Step 1: Write the failing tests**

```python
# dsi_demo/tests/test_composite_score.py
import numpy as np
import pytest

from dsi_demo.composite_score import (
    compute_disturbance_pressure,
    compute_boundary_excursion,
    compute_composite_risk,
)


def test_compute_disturbance_pressure_peaks_at_disturbance_and_decays():
    mask = np.zeros((11, 11), dtype=bool)
    mask[5, 5] = True
    pressure = compute_disturbance_pressure(mask)
    assert pressure[5, 5] == 100.0
    assert pressure[0, 0] < pressure[4, 4] < pressure[5, 5]


def test_compute_disturbance_pressure_empty_mask_is_zero():
    mask = np.zeros((5, 5), dtype=bool)
    pressure = compute_disturbance_pressure(mask)
    assert np.all(pressure == 0)


def test_compute_boundary_excursion_splits_inside_and_outside():
    disturbance = np.zeros((10, 10), dtype=bool)
    disturbance[0:6, 0:1] = True  # 6 disturbed pixels in column 0
    boundary = np.zeros((10, 10), dtype=bool)
    boundary[0:4, :] = True  # boundary covers rows 0-3

    result = compute_boundary_excursion(disturbance, boundary, pixel_area_ha=0.01)

    assert result["inside_ha"] == pytest.approx(0.04)
    assert result["outside_ha"] == pytest.approx(0.02)
    assert result["outside_pct"] == pytest.approx(33.3, abs=0.1)
    assert result["excursion_mask"].sum() == 2


def test_compute_boundary_excursion_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_boundary_excursion(np.zeros((5, 5), dtype=bool), np.zeros((4, 4), dtype=bool), 0.01)


def test_compute_composite_risk_weights_and_category():
    components = {
        "a": np.full((3, 3), 80.0, dtype=np.float32),
        "b": np.full((3, 3), 20.0, dtype=np.float32),
    }
    result = compute_composite_risk(components, weights={"a": 0.5, "b": 0.5})
    assert result["mean"] == pytest.approx(50.0)
    assert result["risk_category"] == "HIGH"


def test_compute_composite_risk_renormalizes_over_active_components():
    components = {"a": np.full((2, 2), 90.0, dtype=np.float32)}
    result = compute_composite_risk(components, weights={"a": 0.5, "b": 0.5})
    assert result["mean"] == pytest.approx(90.0)  # only "a" present -> takes full weight


def test_compute_composite_risk_requires_at_least_one_component():
    with pytest.raises(ValueError):
        compute_composite_risk({}, weights={})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest dsi_demo/tests/test_composite_score.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dsi_demo.composite_score'`

- [ ] **Step 3: Implement `composite_score.py`**

```python
"""
Composite risk-score fusion, generalized from terragrid/iri.py's weighted
multi-component pattern (see `git show feature/terragrid-challenge:terragrid/iri.py`)
for DSI's fraud-detection and compliance use cases.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_disturbance_pressure(disturbance_mask):
    """
    Encroachment-style score (0-100): how close each pixel is to a patch of
    disturbed land. Ported from terragrid/iri.py's compute_encroachment_pressure,
    generalized from "built area" to any binary disturbance mask.
    """
    if not disturbance_mask.any():
        return np.zeros_like(disturbance_mask, dtype=np.float32)

    dist = distance_transform_edt(~disturbance_mask)
    max_dist = max(dist.max(), 1.0)
    pressure = 1.0 - np.clip(dist / max_dist, 0, 1)
    pressure[disturbance_mask] = 1.0
    return np.clip(pressure * 100.0, 0, 100).astype(np.float32)


def compute_boundary_excursion(disturbance_mask, boundary_mask, pixel_area_ha):
    """
    Score how much disturbance falls OUTSIDE a licensed concession/estate
    boundary polygon (encroachment into unlicensed or protected land).

    Args:
        disturbance_mask: 2D bool array, True where land is disturbed/cleared
        boundary_mask: 2D bool array, True where pixel is inside the licensed
            concession/estate polygon (same shape as disturbance_mask)
        pixel_area_ha: area of one pixel in hectares

    Returns:
        dict with inside_ha, outside_ha, outside_pct, excursion_mask
    """
    if disturbance_mask.shape != boundary_mask.shape:
        raise ValueError(
            f"Shape mismatch: disturbance={disturbance_mask.shape} boundary={boundary_mask.shape}"
        )

    inside_mask = disturbance_mask & boundary_mask
    excursion_mask = disturbance_mask & ~boundary_mask

    inside_ha = float(np.sum(inside_mask) * pixel_area_ha)
    outside_ha = float(np.sum(excursion_mask) * pixel_area_ha)
    total_ha = inside_ha + outside_ha
    outside_pct = round(outside_ha / total_ha * 100, 1) if total_ha > 0 else 0.0

    return {
        "inside_ha": round(inside_ha, 2),
        "outside_ha": round(outside_ha, 2),
        "outside_pct": outside_pct,
        "excursion_mask": excursion_mask,
    }


def compute_composite_risk(components, weights):
    """
    Fuse named 0-100 component score maps into a single weighted composite
    map, re-normalizing weights over whichever components are present (same
    active-weight renormalization pattern as terragrid/iri.py's compute_iri —
    lets a caller drop a component, e.g. when SAR is unavailable, without
    manually rebalancing weights).

    Args:
        components: dict of name -> 2D score array (0-100), all same shape
        weights: dict of name -> relative weight (need not sum to 1)

    Returns:
        dict with composite_map (2D, 0-100), mean, risk_category
    """
    if not components:
        raise ValueError("compute_composite_risk requires at least one component")

    shape = next(iter(components.values())).shape
    composite = np.zeros(shape, dtype=np.float32)
    active_weight_sum = sum(weights.get(name, 0) for name in components)

    if active_weight_sum > 0:
        for name, comp_map in components.items():
            composite += (weights.get(name, 0) / active_weight_sum) * comp_map

    composite = np.clip(composite, 0, 100)
    mean_score = float(np.mean(composite))

    if mean_score >= 65:
        risk_category = "CRITICAL"
    elif mean_score >= 45:
        risk_category = "HIGH"
    elif mean_score >= 25:
        risk_category = "MODERATE"
    else:
        risk_category = "LOW"

    return {
        "composite_map": composite,
        "mean": round(mean_score, 1),
        "risk_category": risk_category,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest dsi_demo/tests/test_composite_score.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add dsi_demo/composite_score.py dsi_demo/tests/test_composite_score.py
git commit -m "feat(dsi): add composite risk-scoring utilities ported from terragrid/iri.py"
```

---

### Task 4: Boundary rasterization utilities

**Files:**
- Create: `dsi_demo/boundary_utils.py`
- Test: `dsi_demo/tests/test_boundary_utils.py`

- [ ] **Step 1: Write the failing tests**

```python
# dsi_demo/tests/test_boundary_utils.py
import geopandas as gpd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from dsi_demo.boundary_utils import rasterize_boundary_mask


def _write_test_boundary(tmp_path):
    # 10x10 grid, 1-unit pixels, origin at (0, 10): row 0 = y in [9, 10)
    polygon = Polygon([(0, 5), (5, 5), (5, 10), (0, 10)])  # top-left 5x5 block
    gdf = gpd.GeoDataFrame({"id": ["site_a"]}, geometry=[polygon], crs="EPSG:32748")
    geojson_path = tmp_path / "test_boundary.geojson"
    gdf.to_file(geojson_path, driver="GeoJSON")
    return str(geojson_path)


def test_rasterize_boundary_mask_covers_expected_pixels(tmp_path):
    geojson_path = _write_test_boundary(tmp_path)
    transform = from_origin(0, 10, 1, 1)

    mask = rasterize_boundary_mask(geojson_path, "site_a", transform, (10, 10))

    assert mask.shape == (10, 10)
    assert mask.dtype == bool
    assert mask[0:5, 0:5].all()
    assert not mask[5:10, 5:10].any()
    assert mask.sum() == 25


def test_rasterize_boundary_mask_raises_for_missing_id(tmp_path):
    geojson_path = _write_test_boundary(tmp_path)
    transform = from_origin(0, 10, 1, 1)

    with pytest.raises(ValueError, match="site_b"):
        rasterize_boundary_mask(geojson_path, "site_b", transform, (10, 10))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest dsi_demo/tests/test_boundary_utils.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dsi_demo.boundary_utils'`

- [ ] **Step 3: Implement `boundary_utils.py`**

```python
"""Rasterize GeoJSON concession/estate/port boundary polygons onto a tile's pixel grid."""
import geopandas as gpd
from rasterio.features import rasterize


def rasterize_boundary_mask(geojson_path, feature_id, transform, out_shape, dst_crs=None):
    """
    Rasterize the polygon whose "id" property matches feature_id from a
    GeoJSON FeatureCollection onto a raster grid.

    Args:
        geojson_path: path to a GeoJSON file with a Polygon per feature, each
            carrying an "id" property matching a DSI_SITE_SLUGS value
        feature_id: the "id" value to select
        transform: rasterio Affine transform of the target grid
        out_shape: (height, width) of the target grid
        dst_crs: reproject the polygon to this CRS before rasterizing, if set
            (boundary GeoJSONs are stored in EPSG:4326; tiles are in local UTM)

    Returns:
        2D bool array, True inside the polygon
    """
    gdf = gpd.read_file(geojson_path)
    feature = gdf[gdf["id"] == feature_id]
    if feature.empty:
        raise ValueError(f"No feature with id={feature_id!r} in {geojson_path}")

    if dst_crs is not None and feature.crs != dst_crs:
        feature = feature.to_crs(dst_crs)

    mask = rasterize(
        [(geom, 1) for geom in feature.geometry],
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype="uint8",
    )
    return mask.astype(bool)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest dsi_demo/tests/test_boundary_utils.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add dsi_demo/boundary_utils.py dsi_demo/tests/test_boundary_utils.py
git commit -m "feat(dsi): add GeoJSON boundary rasterization utility"
```

---

### Task 5: Shared geo utility + synthetic demo dataset

**Files:**
- Create: `dsi_demo/geo_utils.py`
- Create: `dsi_demo/generate_synthetic_dataset.py`

Generates the three boundary GeoJSONs and a synthetic export-volume / historical-production dataset. No unit tests (it's a one-shot data-generation script, same style as `pln_demo/download_indonesia_data.py`) — verified by running it and inspecting output.

- [ ] **Step 1: Write `geo_utils.py`**

```python
"""Shared lon/lat <-> local UTM projection helper for DSI site tiles.

Ported from pln_demo/download_indonesia_data.py:83-89, generalized into a
shared util since both the downloader and the synthetic-boundary generator
need it.
"""
from pyproj import Transformer


def latlon_to_utm(lat, lon):
    """Return (epsg_code, utm_x, utm_y) for a WGS84 lon/lat point."""
    zone_number = int((lon + 180) / 6) + 1
    epsg = (32600 + zone_number) if lat >= 0 else (32700 + zone_number)
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    utm_x, utm_y = transformer.transform(lon, lat)
    return epsg, utm_x, utm_y
```

- [ ] **Step 2: Write `generate_synthetic_dataset.py`**

```python
#!/usr/bin/env python3
"""
Generate synthetic demo data for the DSI use cases:
  - concession/estate/port boundary polygons (GeoJSON, stored in EPSG:4326),
    sized to fit inside each site's 2240m x 2240m Sentinel-2 tile
  - synthetic declared export volumes and 12-month historical monthly
    production/footprint time series

No real DSI data is used anywhere in this repo — these are placeholders for
demo purposes only, per the plan's confirmed scope.
"""
import json
import os

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon

from dsi_demo.dsi_config import DSI_SITES, DSI_SITE_SLUGS
from dsi_demo.geo_utils import latlon_to_utm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BOUNDARIES_DIR = os.path.join(SCRIPT_DIR, "boundaries")
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "demo_data", "dsi")

HALF_EXTENT_M = 600  # 1200m square boundary, centered in the 2240m tile,
                       # leaving margin for "outside boundary" disturbance


def _site_polygon_wgs84(site_info, half_extent_m=HALF_EXTENT_M):
    """Build a square boundary polygon in local UTM, sized in meters, then
    reproject to WGS84 for storage (GeoJSON convention)."""
    epsg, cx, cy = latlon_to_utm(site_info["lat"], site_info["lon"])
    utm_polygon = Polygon([
        (cx - half_extent_m, cy - half_extent_m),
        (cx + half_extent_m, cy - half_extent_m),
        (cx + half_extent_m, cy + half_extent_m),
        (cx - half_extent_m, cy + half_extent_m),
    ])
    to_wgs84 = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    wgs84_coords = [to_wgs84.transform(x, y) for x, y in utm_polygon.exterior.coords]
    return Polygon(wgs84_coords)


def _write_boundary_file(filename, site_names):
    slugs, polygons = [], []
    for name in site_names:
        slugs.append(DSI_SITE_SLUGS[name])
        polygons.append(_site_polygon_wgs84(DSI_SITES[name]))

    gdf = gpd.GeoDataFrame({"id": slugs, "name": site_names}, geometry=polygons, crs="EPSG:4326")
    os.makedirs(BOUNDARIES_DIR, exist_ok=True)
    out_path = os.path.join(BOUNDARIES_DIR, filename)
    gdf.to_file(out_path, driver="GeoJSON")
    print(f"  Wrote {out_path} ({len(site_names)} features)")


def _month_labels(start_year, start_month, count):
    labels = []
    y, m = start_year, start_month
    for _ in range(count):
        labels.append(f"{y}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return labels


def _synthetic_monthly_series(base_value, trend_per_month, months=12, seed=0):
    rng = np.random.default_rng(seed)
    labels = _month_labels(2025, 8, months)
    values = []
    for i in range(months):
        noise = rng.normal(0, base_value * 0.05)
        values.append(round(max(base_value + trend_per_month * i + noise, 0), 2))
    return [{"month": m, "value": v} for m, v in zip(labels, values)]


def _write_synthetic_export_data():
    declared_volumes = {
        "kideco_paser": 48000.0,
        "adaro_tabalong": 61000.0,
    }
    historical_monthly_footprint_ha = {
        "kideco_paser": _synthetic_monthly_series(base_value=4.0, trend_per_month=0.15, seed=1),
        "adaro_tabalong": _synthetic_monthly_series(base_value=5.2, trend_per_month=0.22, seed=2),
    }
    historical_monthly_stockpile_ha = {
        "tarahan_terminal": _synthetic_monthly_series(base_value=8.0, trend_per_month=-0.05, seed=3),
    }

    payload = {
        "declared_volumes": declared_volumes,
        "historical_monthly_footprint_ha": historical_monthly_footprint_ha,
        "historical_monthly_stockpile_ha": historical_monthly_stockpile_ha,
    }

    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, "synthetic_export_data.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Wrote {out_path}")


def main():
    print("=" * 70)
    print("  DSI Synthetic Demo Data Generator")
    print("=" * 70)

    coal_sites = [n for n, i in DSI_SITES.items() if i["type"] == "Coal Mining Concession"]
    cpo_sites = [n for n, i in DSI_SITES.items() if i["type"] == "Oil Palm Estate"]
    port_sites = [n for n, i in DSI_SITES.items() if i["type"] == "Coal Export Port"]

    _write_boundary_file("coal_concessions.geojson", coal_sites)
    _write_boundary_file("cpo_estates.geojson", cpo_sites)
    _write_boundary_file("ports.geojson", port_sites)
    _write_synthetic_export_data()

    print("=" * 70)
    print("  Done.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run the script and verify output**

Run: `python -m dsi_demo.generate_synthetic_dataset`
Expected: prints 3 "Wrote ... (N features)" lines and 1 "Wrote .../synthetic_export_data.json" line; verify with:

```bash
python -c "
import geopandas as gpd
gdf = gpd.read_file('dsi_demo/boundaries/coal_concessions.geojson')
print(gdf[['id', 'name']])
assert len(gdf) == 2
"
```

Expected: prints the 2 coal concession features, no assertion error.

- [ ] **Step 4: Commit**

```bash
git add dsi_demo/geo_utils.py dsi_demo/generate_synthetic_dataset.py dsi_demo/boundaries/ demo_data/dsi/synthetic_export_data.json
git commit -m "feat(dsi): add synthetic boundary and export-volume dataset generator"
```

---

### Task 6: Real satellite data acquisition (bitemporal Sentinel-2 + Sentinel-1 SAR)

**Files:**
- Create: `dsi_demo/sar_ingest.py`
- Create: `dsi_demo/download_dsi_data.py`

Both scripts hit the live Element84 `earth-search` STAC catalog — same catalog `pln_demo/download_indonesia_data.py` already uses for Sentinel-2, extended here to also pull real Sentinel-1 GRD (which `pln_demo` never did). No unit tests (network I/O against a live catalog); verified by running and inspecting the downloaded GeoTIFFs.

- [ ] **Step 1: Write `sar_ingest.py`**

```python
#!/usr/bin/env python3
"""
Download a Sentinel-1 GRD (VV/VH) tile for a DSI site, matching the same
224x224 @ 10m grid used for Sentinel-2 tiles. This is the real SAR source
pln_demo never had — it only ever generated SAR from optical via TerraMind,
which defeats the "works through cloud cover" value proposition DSI needs
for concession compliance monitoring.
"""
import os

import numpy as np
import rasterio
from pystac_client import Client
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.windows import from_bounds

from dsi_demo.geo_utils import latlon_to_utm

TILE_SIZE = 224
PIXEL_RES = 10
TILE_EXTENT = TILE_SIZE * PIXEL_RES
BAND_KEYS = ["vv", "vh"]
BAND_NAMES = ["VV", "VH"]


def search_sentinel1(client, lat, lon, date_range):
    """Search for the most recent Sentinel-1 GRD scene covering a point."""
    point = {"type": "Point", "coordinates": [lon, lat]}
    search = client.search(
        collections=["sentinel-1-grd"], intersects=point, datetime=date_range, max_items=10,
    )
    items = list(search.items())
    if not items:
        print(f"  ERROR: No Sentinel-1 GRD scenes found for {date_range}.")
        return None
    best = max(items, key=lambda x: x.datetime)  # most recent
    print(f"  Best scene: {best.id} | Date: {best.datetime}")
    return best


def download_s1_tile(item, lat, lon, output_path):
    """Download a 224x224 2-band (VV/VH) GeoTIFF centered on (lat, lon)."""
    utm_epsg, center_x, center_y = latlon_to_utm(lat, lon)
    half = TILE_EXTENT / 2.0
    xmin, xmax = center_x - half, center_x + half
    ymin, ymax = center_y - half, center_y + half

    all_bands = np.zeros((len(BAND_KEYS), TILE_SIZE, TILE_SIZE), dtype=np.float32)
    success_count = 0

    for i, band_key in enumerate(BAND_KEYS):
        asset = item.assets.get(band_key)
        if asset is None:
            print(f"    SKIP: Band '{band_key}' unavailable")
            continue
        with rasterio.open(asset.href) as src:
            src_epsg = src.crs.to_epsg() if src.crs else None
            if src_epsg and src_epsg != utm_epsg:
                t = Transformer.from_crs(f"EPSG:{utm_epsg}", f"EPSG:{src_epsg}", always_xy=True)
                bxmin, bymin = t.transform(xmin, ymin)
                bxmax, bymax = t.transform(xmax, ymax)
            else:
                bxmin, bymin, bxmax, bymax = xmin, ymin, xmax, ymax

            window = from_bounds(bxmin, bymin, bxmax, bymax, src.transform)
            data = src.read(
                1, window=window, out_shape=(TILE_SIZE, TILE_SIZE),
                resampling=Resampling.bilinear, boundless=True, fill_value=0,
            )
            all_bands[i] = data.astype(np.float32)
            success_count += 1
            print(f"    Band {BAND_NAMES[i]}: range=[{data.min():.4f}, {data.max():.4f}]")

    if success_count == 0:
        print("  FAILED: No SAR bands downloaded.")
        return False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    profile = {
        "driver": "GTiff", "dtype": "float32", "width": TILE_SIZE, "height": TILE_SIZE,
        "count": len(BAND_KEYS), "crs": CRS.from_epsg(utm_epsg),
        "transform": transform_from_bounds(xmin, ymin, xmax, ymax, TILE_SIZE, TILE_SIZE),
        "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(all_bands)
        for idx, name in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(idx, name)
    print(f"    SAVED: {output_path}")
    return True


def fetch_sar_tile(lat, lon, date_range, output_path):
    """Convenience entrypoint used by download_dsi_data.py."""
    client = Client.open("https://earth-search.aws.element84.com/v1")
    item = search_sentinel1(client, lat, lon, date_range)
    if item is None:
        return False
    return download_s1_tile(item, lat, lon, output_path)
```

- [ ] **Step 2: Write `download_dsi_data.py`**

```python
#!/usr/bin/env python3
"""
Download bitemporal Sentinel-2 L2A tiles (T0 baseline, T1 current) for every
DSI_SITES site, plus a current-date Sentinel-1 GRD tile for the concession-
compliance use case. Sentinel-2 band pull/reprojection logic is ported
verbatim from pln_demo/download_indonesia_data.py (search_sentinel2,
download_tile) and looped over two date ranges instead of one.
"""
import os

import numpy as np
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.windows import from_bounds

from dsi_demo.dsi_config import DSI_SITES, DSI_SITE_SLUGS
from dsi_demo.geo_utils import latlon_to_utm
from dsi_demo.sar_ingest import fetch_sar_tile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "demo_data", "dsi")

BAND_KEYS = [
    "coastal", "blue", "green", "red", "rededge1", "rededge2",
    "rededge3", "nir", "nir08", "nir09", "swir16", "swir22",
]
BAND_NAMES = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]

TILE_SIZE = 224
PIXEL_RES = 10
TILE_EXTENT = TILE_SIZE * PIXEL_RES
MAX_CLOUD_COVER = 15

DATE_RANGE_T0 = "2023-06-01/2023-12-31"  # baseline
DATE_RANGE_T1 = "2025-06-01/2026-06-30"  # current


def search_sentinel2(client, lat, lon, date_range, max_cloud):
    """Search for least-cloudy Sentinel-2 L2A scene covering a point."""
    point = {"type": "Point", "coordinates": [lon, lat]}
    search = client.search(
        collections=["sentinel-2-l2a"], intersects=point, datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud}}, max_items=20,
    )
    items = list(search.items())
    if not items:
        print(f"  WARNING: No scenes found with <{max_cloud}% cloud. Trying 30%...")
        search = client.search(
            collections=["sentinel-2-l2a"], intersects=point, datetime=date_range,
            query={"eo:cloud_cover": {"lt": 30}}, max_items=20,
        )
        items = list(search.items())
    if not items:
        print("  ERROR: No scenes found at all.")
        return None
    best = min(items, key=lambda x: x.properties.get("eo:cloud_cover", 100))
    print(f"  Best scene: {best.id} | Cloud: {best.properties.get('eo:cloud_cover', '?')}% | Date: {best.datetime}")
    return best


def download_tile(item, lat, lon, output_path):
    """Download 224x224 12-band GeoTIFF centered on (lat, lon)."""
    utm_epsg, center_x, center_y = latlon_to_utm(lat, lon)
    half = TILE_EXTENT / 2.0
    xmin, xmax = center_x - half, center_x + half
    ymin, ymax = center_y - half, center_y + half

    all_bands = np.zeros((len(BAND_KEYS), TILE_SIZE, TILE_SIZE), dtype=np.int16)
    success_count = 0

    for i, band_key in enumerate(BAND_KEYS):
        asset = item.assets.get(band_key)
        if asset is None:
            print(f"    SKIP: Band '{band_key}' unavailable")
            continue
        with rasterio.open(asset.href) as src:
            src_epsg = src.crs.to_epsg() if src.crs else None
            if src_epsg and src_epsg != utm_epsg:
                t = Transformer.from_crs(f"EPSG:{utm_epsg}", f"EPSG:{src_epsg}", always_xy=True)
                bxmin, bymin = t.transform(xmin, ymin)
                bxmax, bymax = t.transform(xmax, ymax)
            else:
                bxmin, bymin, bxmax, bymax = xmin, ymin, xmax, ymax

            window = from_bounds(bxmin, bymin, bxmax, bymax, src.transform)
            data = src.read(
                1, window=window, out_shape=(TILE_SIZE, TILE_SIZE),
                resampling=Resampling.bilinear, boundless=True, fill_value=0,
            )
            all_bands[i] = data.astype(np.int16)
            success_count += 1

    if success_count == 0:
        print("  FAILED: No bands downloaded.")
        return False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    profile = {
        "driver": "GTiff", "dtype": "int16", "width": TILE_SIZE, "height": TILE_SIZE,
        "count": len(BAND_KEYS), "crs": CRS.from_epsg(utm_epsg),
        "transform": transform_from_bounds(xmin, ymin, xmax, ymax, TILE_SIZE, TILE_SIZE),
        "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(all_bands)
        for idx, name in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(idx, name)
    print(f"    SAVED: {output_path}")
    return True


def main():
    print("=" * 70)
    print("  DSI Indonesia - Bitemporal Sentinel-2 + Sentinel-1 Downloader")
    print("=" * 70)

    client = Client.open("https://earth-search.aws.element84.com/v1")
    results = {}

    for site_name, info in DSI_SITES.items():
        slug = DSI_SITE_SLUGS[site_name]
        lat, lon = info["lat"], info["lon"]
        print(f"\n{'-' * 60}\n  Site: {site_name} ({info['region']})")

        for label, date_range in [("t0", DATE_RANGE_T0), ("t1", DATE_RANGE_T1)]:
            item = search_sentinel2(client, lat, lon, date_range, MAX_CLOUD_COVER)
            if item is None:
                results[f"{slug}_{label}"] = False
                continue
            out_path = os.path.join(OUTPUT_DIR, f"{slug}_{label}_s2l2a.tif")
            results[f"{slug}_{label}"] = download_tile(item, lat, lon, out_path)

        if info["type"] in ("Coal Mining Concession", "Oil Palm Estate"):
            s1_path = os.path.join(OUTPUT_DIR, f"{slug}_t1_s1grd.tif")
            results[f"{slug}_s1"] = fetch_sar_tile(lat, lon, DATE_RANGE_T1, s1_path)

    print(f"\n{'=' * 70}\n  DOWNLOAD SUMMARY")
    for key, ok in results.items():
        print(f"  [{'OK' if ok else 'FAILED':>6s}] {key}")
    print(f"  Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run and verify (requires network access)**

Run: `python -m dsi_demo.download_dsi_data`
Expected: for each of the 5 sites, T0 and T1 Sentinel-2 tiles download (`OK`), and the 4 coal/CPO sites also get a Sentinel-1 tile; verify with:

```bash
ls -la demo_data/dsi/*.tif
python -c "
import rasterio
with rasterio.open('demo_data/dsi/kideco_paser_t0_s2l2a.tif') as src:
    assert src.count == 12 and src.width == 224 and src.height == 224
with rasterio.open('demo_data/dsi/kideco_paser_t1_s1grd.tif') as src:
    assert src.count == 2 and src.width == 224
print('OK')
"
```

If offline or the STAC catalog is unreachable, note that in the task and continue — subsequent tasks can be developed and unit-tested without live data, but manual verification of `data_loader.py`, the analyzer wrappers, and the Streamlit tabs (Tasks 7, 9, 12, 14, 16, 18) needs these files present.

- [ ] **Step 4: Commit**

```bash
git add dsi_demo/sar_ingest.py dsi_demo/download_dsi_data.py
git commit -m "feat(dsi): add bitemporal Sentinel-2 and real Sentinel-1 SAR ingestion"
```

---

### Task 7: Data loader

**Files:**
- Create: `dsi_demo/data_loader.py`

Loads the GeoTIFFs produced by Task 6 into TerraMind-ready tensors, and rasterizes the matching boundary mask via Task 4's `boundary_utils`. No unit tests (thin file-I/O glue); verified manually once Task 6's data exists.

- [ ] **Step 1: Write `data_loader.py`**

```python
"""File I/O helpers for the DSI demo: loads bitemporal GeoTIFF tensors and
rasterized boundary masks for a given DSI_SITES site."""
import os

import numpy as np
import rasterio
import torch

from dsi_demo.boundary_utils import rasterize_boundary_mask
from dsi_demo.dsi_config import DSI_SITES, DSI_SITE_SLUGS

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "demo_data", "dsi")
BOUNDARIES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boundaries")

BOUNDARY_FILE_BY_TYPE = {
    "Coal Mining Concession": "coal_concessions.geojson",
    "Oil Palm Estate": "cpo_estates.geojson",
    "Coal Export Port": "ports.geojson",
}


def _load_tensor(path):
    with rasterio.open(path) as src:
        data = src.read()
    return torch.tensor(data.astype(np.float32)).unsqueeze(0)


def load_bitemporal_tensors(site_name):
    """Load (t0_tensor, t1_tensor) 12-band Sentinel-2 GeoTIFFs for a site."""
    slug = DSI_SITE_SLUGS[site_name]
    t0_path = os.path.join(DATA_DIR, f"{slug}_t0_s2l2a.tif")
    t1_path = os.path.join(DATA_DIR, f"{slug}_t1_s2l2a.tif")
    return _load_tensor(t0_path), _load_tensor(t1_path)


def load_sar_tensor(site_name):
    """Load the current-date (T1) 2-band Sentinel-1 GRD GeoTIFF for a site."""
    slug = DSI_SITE_SLUGS[site_name]
    s1_path = os.path.join(DATA_DIR, f"{slug}_t1_s1grd.tif")
    return _load_tensor(s1_path)


def load_boundary_mask(site_name, out_shape=(224, 224)):
    """Rasterize the site's licensed boundary polygon onto the tile grid."""
    slug = DSI_SITE_SLUGS[site_name]
    info = DSI_SITES[site_name]
    boundary_file = BOUNDARY_FILE_BY_TYPE[info["type"]]
    geojson_path = os.path.join(BOUNDARIES_DIR, boundary_file)

    t0_path = os.path.join(DATA_DIR, f"{slug}_t0_s2l2a.tif")
    with rasterio.open(t0_path) as src:
        transform, crs = src.transform, src.crs

    return rasterize_boundary_mask(geojson_path, slug, transform, out_shape, dst_crs=crs)
```

- [ ] **Step 2: Verify manually (requires Task 6's downloaded data)**

Run:

```bash
python -c "
from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
t0, t1 = load_bitemporal_tensors('Kideco Coal Concession (Paser)')
print('t0', t0.shape, 't1', t1.shape)
mask = load_boundary_mask('Kideco Coal Concession (Paser)')
print('boundary pixels:', mask.sum(), '/', mask.size)
"
```

Expected: `t0 torch.Size([1, 12, 224, 224]) t1 torch.Size([1, 12, 224, 224])` and a boundary pixel count roughly consistent with a ~1200m x 1200m square inside a 2240m tile (very roughly 1440x1440m² / 100m² ≈ 20,000 px out of 50,176 total — exact count depends on the site's UTM projection).

- [ ] **Step 3: Commit**

```bash
git add dsi_demo/data_loader.py
git commit -m "feat(dsi): add bitemporal tensor and boundary mask data loader"
```

---

## Sprint 1 — Use Case 1: Independent Production & Export Verification

### Task 8: Export plausibility scoring

**Files:**
- Modify: `dsi_demo/dsi_analysis.py` (create)
- Test: `dsi_demo/tests/test_dsi_analysis.py` (create)

`dsi_analysis.py` holds both the pure, unit-tested `_score_*` functions (this task starts it) and the `DSITerraMindAnalyzer` class that wraps them with real TerraMind calls (Task 9). Splitting pure scoring logic from model inference is what makes the scoring logic testable without a GPU or downloaded model weights.

- [ ] **Step 1: Write the failing test**

```python
# dsi_demo/tests/test_dsi_analysis.py
import numpy as np
import pytest

from dsi_demo.dsi_analysis import _score_export_plausibility


def test_score_export_plausibility_flags_large_discrepancy():
    lulc_t0 = np.full((10, 10), 2, dtype=np.int64)
    lulc_t1 = lulc_t0.copy()
    lulc_t1[0:5, :] = 8  # 50 px * 0.01 ha = 0.5 ha newly disturbed

    result = _score_export_plausibility(
        lulc_t0, lulc_t1, declared_volume_tonnes=10000.0, yield_factor_tonnes_per_ha=1000.0,
    )
    assert result["estimated_volume_tonnes"] == pytest.approx(500.0)
    assert result["discrepancy_pct"] == pytest.approx(1900.0)
    assert result["flagged"] is True


def test_score_export_plausibility_within_threshold_not_flagged():
    lulc_t0 = np.full((10, 10), 2, dtype=np.int64)
    lulc_t1 = lulc_t0.copy()
    lulc_t1[0:5, :] = 8  # 0.5 ha growth

    result = _score_export_plausibility(
        lulc_t0, lulc_t1, declared_volume_tonnes=520.0, yield_factor_tonnes_per_ha=1000.0,
    )
    assert result["flagged"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dsi_demo.dsi_analysis'`

- [ ] **Step 3: Create `dsi_analysis.py` with the pure scoring function**

```python
"""
DSI TerraMind Analysis Engine.

Split into pure `_score_*` functions (unit-tested without a GPU or model
weights) and the DSITerraMindAnalyzer class (Task 9) that calls TerraMind and
delegates to these functions.
"""
import numpy as np

from dsi_demo.change_detection import compute_footprint_growth
from dsi_demo.dsi_config import DISTURBANCE_CLASSES, PIXEL_AREA_HA


def _score_export_plausibility(
    lulc_t0, lulc_t1, declared_volume_tonnes, yield_factor_tonnes_per_ha,
    boundary_mask=None, discrepancy_threshold_pct=25.0,
):
    """
    Cross-check a declared export volume against satellite-observed
    disturbed-footprint growth between two dates.

    Args:
        lulc_t0: 2D LULC class array, baseline date
        lulc_t1: 2D LULC class array, current date
        declared_volume_tonnes: exporter-declared production for the period
        yield_factor_tonnes_per_ha: assumed tonnes of production per hectare
            of newly-disturbed footprint (commodity/site-specific estimate)
        boundary_mask: optional 2D bool array restricting analysis to a
            licensed concession boundary
        discrepancy_threshold_pct: |discrepancy| at or above this flags for review

    Returns:
        dict with footprint_growth_ha, estimated_volume_tonnes,
        declared_volume_tonnes, discrepancy_pct, flagged, new_disturbance_mask
    """
    if boundary_mask is not None:
        lulc_t0 = np.where(boundary_mask, lulc_t0, -1)
        lulc_t1 = np.where(boundary_mask, lulc_t1, -1)

    growth = compute_footprint_growth(lulc_t0, lulc_t1, PIXEL_AREA_HA, DISTURBANCE_CLASSES)
    estimated_volume_tonnes = round(growth["growth_ha"] * yield_factor_tonnes_per_ha, 1)

    if estimated_volume_tonnes > 0:
        discrepancy_pct = round(
            (declared_volume_tonnes - estimated_volume_tonnes) / estimated_volume_tonnes * 100, 1
        )
    else:
        discrepancy_pct = 0.0 if declared_volume_tonnes == 0 else 100.0

    flagged = abs(discrepancy_pct) >= discrepancy_threshold_pct

    return {
        "footprint_growth_ha": growth["growth_ha"],
        "estimated_volume_tonnes": estimated_volume_tonnes,
        "declared_volume_tonnes": declared_volume_tonnes,
        "discrepancy_pct": discrepancy_pct,
        "flagged": flagged,
        "new_disturbance_mask": growth["new_disturbance_mask"],
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add dsi_demo/dsi_analysis.py dsi_demo/tests/test_dsi_analysis.py
git commit -m "feat(dsi): add export plausibility scoring for anti-fraud verification"
```

---

### Task 9: DSITerraMindAnalyzer + export verification wrapper

**Files:**
- Modify: `dsi_demo/dsi_analysis.py`

Adds the TerraMind model wrapper (same pattern as `pln_demo/pln_analysis.py:154-229`) plus the visualization converters it needs, and the `analyze_export_plausibility()` method that calls the model and delegates to Task 8's pure function. Requires real model weights (~500MB download on first run) — verified manually, not unit tested.

- [ ] **Step 1: Add viz helpers and the analyzer class to `dsi_analysis.py`**

Append to `dsi_demo/dsi_analysis.py` (add these imports at the top alongside the existing ones, and the rest at the bottom of the file):

```python
# Add to the top of dsi_demo/dsi_analysis.py, alongside `import numpy as np`:
import sys
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import hex2color, LinearSegmentedColormap
from terratorch.registry import FULL_MODEL_REGISTRY

# ---------------------------------------------------------------------------
# Visualization helpers (ported from pln_demo/pln_analysis.py:21-119)
# ---------------------------------------------------------------------------
COLORBLIND_HEX = [
    "#000000", "#3171AD", "#469C76", "#83CA70", "#EAE159",
    "#C07CB8", "#C19368", "#6FB2E4", "#F1F1F1", "#C66526",
]
COLORBLIND_RGB = [hex2color(h) for h in COLORBLIND_HEX]
LULC_CMAP = LinearSegmentedColormap.from_list("lulc", COLORBLIND_RGB, N=10)
LULC_CLASS_NAMES = [
    "No Data", "Water", "Trees", "Grass", "Flooded Veg",
    "Crops", "Scrub", "Built Area", "Bare Ground", "Snow/Ice",
]


def select_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def s2_to_rgb(data, gamma=0.7):
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()
    if data.ndim == 4:
        data = data[0]
    rgb = data[[3, 2, 1]].transpose((1, 2, 0))
    lo, hi = np.quantile(rgb, [0.0, 0.99])
    lo = max(lo, 0)
    hi = max(hi, 2000)
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    if gamma:
        rgb = np.power(rgb, gamma)
    return (rgb * 255).round().astype(np.uint8)


def lulc_to_rgb(data, num_classes=10):
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()
    while data.ndim > 2:
        if data.shape[0] == num_classes:
            data = data.argmax(axis=0)
        else:
            data = data[0]
    rgb = LULC_CMAP(data / (num_classes - 1))[:, :, :3]
    return (rgb * 255).round().clip(0, 255).astype(np.uint8)


def _extract_lulc_classes(lulc_tensor):
    """Convert a generated LULC tensor (10 softmax channels, or already
    argmaxed) to a 2D class-ID array."""
    lulc_data = lulc_tensor.cpu().numpy()
    if lulc_data.ndim == 4:
        lulc_data = lulc_data[0]
    if lulc_data.shape[0] == 10:
        return lulc_data.argmax(axis=0)
    return lulc_data[0] if lulc_data.ndim == 3 else lulc_data


# ---------------------------------------------------------------------------
# TerraMind model wrapper (ported from pln_demo/pln_analysis.py:154-230)
# ---------------------------------------------------------------------------
class DSITerraMindAnalyzer:
    """Wraps TerraMind generation models for DSI export-governance analysis."""

    def __init__(self, model_size="base", device=None, timesteps=10):
        self.device = device or select_device()
        self.model_size = model_size
        self.timesteps = timesteps
        self._models = {}
        print(f"[DSI Analyzer] Device: {self.device} | Model: terramind_v1_{model_size}_generate")

    def _get_model(self, input_modalities, output_modalities):
        key = (tuple(input_modalities), tuple(output_modalities))
        if key not in self._models:
            model = FULL_MODEL_REGISTRY.build(
                f"terramind_v1_{self.model_size}_generate",
                modalities=input_modalities, output_modalities=output_modalities,
                pretrained=True, standardize=True,
            )
            model = model.to(self.device)
            model.eval()
            self._models[key] = model
        return self._models[key]

    def generate(self, input_tensor, input_modality="S2L2A", output_modalities=None, verbose=None):
        if output_modalities is None:
            output_modalities = ["LULC"]
        if verbose is None:
            try:
                import streamlit.runtime.scriptrunner  # noqa: F401
                verbose = False
            except (ImportError, ModuleNotFoundError):
                verbose = True

        model = self._get_model([input_modality], output_modalities)
        input_tensor = input_tensor.to(self.device)

        with torch.no_grad():
            import io
            _orig_stderr = sys.stderr
            try:
                if not verbose:
                    sys.stderr = io.StringIO()
                generated = model(input_tensor, verbose=verbose, timesteps=self.timesteps)
            except BrokenPipeError:
                sys.stderr = io.StringIO()
                generated = model(input_tensor, verbose=False, timesteps=self.timesteps)
            finally:
                sys.stderr = _orig_stderr

        return generated

    def generate_pair(self, input_t0, input_t1, output_modalities=None):
        """Run `generate` independently on two dates, reusing the cached model."""
        generated_t0 = self.generate(input_t0, output_modalities=output_modalities)
        generated_t1 = self.generate(input_t1, output_modalities=output_modalities)
        return generated_t0, generated_t1

    def analyze_export_plausibility(
        self, input_t0, input_t1, declared_volume_tonnes, yield_factor_tonnes_per_ha,
        boundary_mask=None,
    ):
        """Generate bitemporal LULC and score export plausibility (Task 8)."""
        generated_t0, generated_t1 = self.generate_pair(input_t0, input_t1, output_modalities=["LULC"])
        lulc_t0 = _extract_lulc_classes(generated_t0["LULC"])
        lulc_t1 = _extract_lulc_classes(generated_t1["LULC"])

        result = _score_export_plausibility(
            lulc_t0, lulc_t1, declared_volume_tonnes, yield_factor_tonnes_per_ha, boundary_mask
        )
        result["lulc_t0"] = generated_t0["LULC"]
        result["lulc_t1"] = generated_t1["LULC"]
        return result
```

- [ ] **Step 2: Confirm the existing unit tests still pass**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: 2 passed (the pure function is unaffected by the new class)

- [ ] **Step 3: Manually verify against real data (requires Task 6/7's downloaded tiles)**

```bash
python -c "
from dsi_demo.data_loader import load_bitemporal_tensors
from dsi_demo.dsi_analysis import DSITerraMindAnalyzer

t0, t1 = load_bitemporal_tensors('Kideco Coal Concession (Paser)')
analyzer = DSITerraMindAnalyzer(model_size='base')
result = analyzer.analyze_export_plausibility(t0, t1, declared_volume_tonnes=48000.0, yield_factor_tonnes_per_ha=1200.0)
print({k: v for k, v in result.items() if k not in ('new_disturbance_mask', 'lulc_t0', 'lulc_t1')})
"
```

Expected: downloads TerraMind base checkpoint on first run (~500MB), then prints a dict with `footprint_growth_ha`, `estimated_volume_tonnes`, `discrepancy_pct`, `flagged` — no exceptions.

- [ ] **Step 4: Commit**

```bash
git add dsi_demo/dsi_analysis.py
git commit -m "feat(dsi): add DSITerraMindAnalyzer and export verification wrapper"
```

---

### Task 10: Export Verification Streamlit tab

**Files:**
- Create: `dsi_demo/tabs/__init__.py`
- Create: `dsi_demo/tabs/export_verification_tab.py`

Manual verification only — Streamlit UI code, same as `pln_demo/app.py`, which has no test suite.

- [ ] **Step 1: Create the tabs package**

```python
# dsi_demo/tabs/__init__.py
```

- [ ] **Step 2: Write `export_verification_tab.py`**

```python
"""Streamlit tab: Independent Production & Export Verification."""
import numpy as np
import streamlit as st

from dsi_demo.data_loader import load_bitemporal_tensors
from dsi_demo.dsi_analysis import lulc_to_rgb
from dsi_demo.dsi_config import DSI_SITES


def render(analyzer):
    st.header("Independent Production & Export Verification")
    st.caption(
        "Cross-checks declared export volume against satellite-observed mining/"
        "clearing footprint growth between two dates. Turns self-reported export "
        "paperwork into an independently verifiable claim."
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

    if st.button("Run Verification", key="ev_run"):
        with st.spinner("Generating bitemporal land-cover classification..."):
            t0_tensor, t1_tensor = load_bitemporal_tensors(site_name)
            result = analyzer.analyze_export_plausibility(
                t0_tensor, t1_tensor, declared_volume, yield_factor
            )
        st.session_state["ev_result"] = result

    result = st.session_state.get("ev_result")
    if result:
        col1, col2, col3 = st.columns(3)
        col1.metric("Footprint growth", f"{result['footprint_growth_ha']:.2f} ha")
        col2.metric("Estimated production", f"{result['estimated_volume_tonnes']:,.0f} t")
        col3.metric("Declared vs. estimated", f"{result['discrepancy_pct']:+.1f}%")

        if result["flagged"]:
            st.error(
                f"FLAGGED: declared volume differs from satellite-estimated production "
                f"by {result['discrepancy_pct']:+.1f}%, exceeding the review threshold. "
                f"Recommend manual audit."
            )
        else:
            st.success("Declared volume is plausible given observed footprint growth.")

        disturbance_viz = result["new_disturbance_mask"].astype(np.uint8) * 8
        st.image(
            lulc_to_rgb(disturbance_viz),
            caption="Newly disturbed area (T0 -> T1), shown in Bare Ground color",
            use_container_width=True,
        )
```

- [ ] **Step 3: Manually verify in isolation**

```bash
python -c "
import ast
ast.parse(open('dsi_demo/tabs/export_verification_tab.py').read())
print('syntax OK')
"
```

Expected: `syntax OK` (full interactive verification happens in Task 16 once `app.py` wires all tabs together)

- [ ] **Step 4: Commit**

```bash
git add dsi_demo/tabs/__init__.py dsi_demo/tabs/export_verification_tab.py
git commit -m "feat(dsi): add Export Verification Streamlit tab"
```

---

## Sprint 2 — Use Case 2: Deforestation-Free CPO Traceability

### Task 11: Deforestation risk scoring + analyzer wrapper

**Files:**
- Modify: `dsi_demo/dsi_analysis.py`
- Modify: `dsi_demo/tests/test_dsi_analysis.py`

- [ ] **Step 1: Add the failing tests**

Append to `dsi_demo/tests/test_dsi_analysis.py`:

```python
from dsi_demo.dsi_analysis import _score_deforestation_risk


def test_score_deforestation_risk_flags_conversion_inside_boundary():
    baseline = np.full((10, 10), 2, dtype=np.int64)
    current = baseline.copy()
    current[0:3, :] = 8
    boundary = np.ones((10, 10), dtype=bool)

    result = _score_deforestation_risk(baseline, current, boundary)
    assert result["forest_loss_ha"] == pytest.approx(0.3)
    assert result["eudr_status"] == "NON_COMPLIANT"


def test_score_deforestation_risk_ignores_loss_outside_boundary():
    baseline = np.full((10, 10), 2, dtype=np.int64)
    current = baseline.copy()
    current[0:3, :] = 8
    boundary = np.zeros((10, 10), dtype=bool)
    boundary[5:10, :] = True  # boundary doesn't cover the cleared rows

    result = _score_deforestation_risk(baseline, current, boundary)
    assert result["forest_loss_ha"] == 0.0
    assert result["eudr_status"] == "COMPLIANT"
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: FAIL — `ImportError: cannot import name '_score_deforestation_risk'`

- [ ] **Step 3: Add the pure function and analyzer method to `dsi_analysis.py`**

Add to the imports at the top:

```python
from dsi_demo.change_detection import compute_footprint_growth, compute_forest_loss
from dsi_demo.dsi_config import DISTURBANCE_CLASSES, FOREST_CLASS, PIXEL_AREA_HA
```

Add near `_score_export_plausibility`:

```python
def _score_deforestation_risk(lulc_baseline, lulc_current, estate_boundary_mask):
    """
    Detect forest-to-plantation conversion inside an estate boundary since a
    fixed baseline date (e.g. the EUDR cutoff), for deforestation-free CPO
    certification.
    """
    lulc_baseline_masked = np.where(estate_boundary_mask, lulc_baseline, -1)
    lulc_current_masked = np.where(estate_boundary_mask, lulc_current, -1)

    loss = compute_forest_loss(lulc_baseline_masked, lulc_current_masked, PIXEL_AREA_HA, FOREST_CLASS)
    compliant = loss["forest_loss_ha"] == 0.0

    return {**loss, "eudr_status": "COMPLIANT" if compliant else "NON_COMPLIANT"}
```

Add to `DSITerraMindAnalyzer`:

```python
    def analyze_deforestation_risk(self, input_baseline, input_current, estate_boundary_mask):
        """Generate baseline/current LULC and score EUDR deforestation risk (Task 11)."""
        generated_baseline, generated_current = self.generate_pair(
            input_baseline, input_current, output_modalities=["LULC"]
        )
        lulc_baseline = _extract_lulc_classes(generated_baseline["LULC"])
        lulc_current = _extract_lulc_classes(generated_current["LULC"])

        result = _score_deforestation_risk(lulc_baseline, lulc_current, estate_boundary_mask)
        result["lulc_baseline"] = generated_baseline["LULC"]
        result["lulc_current"] = generated_current["LULC"]
        return result
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: 4 passed

- [ ] **Step 5: Manually verify against real data**

```bash
python -c "
from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_analysis import DSITerraMindAnalyzer

t0, t1 = load_bitemporal_tensors('Kotawaringin CPO Estate')
mask = load_boundary_mask('Kotawaringin CPO Estate')
analyzer = DSITerraMindAnalyzer(model_size='base')
result = analyzer.analyze_deforestation_risk(t0, t1, mask)
print({k: v for k, v in result.items() if 'mask' not in k and 'lulc' not in k})
"
```

Expected: prints a dict with `baseline_forest_ha`, `current_forest_ha`, `forest_loss_ha`, `forest_loss_pct`, `eudr_status`.

- [ ] **Step 6: Commit**

```bash
git add dsi_demo/dsi_analysis.py dsi_demo/tests/test_dsi_analysis.py
git commit -m "feat(dsi): add deforestation risk scoring for CPO traceability"
```

---

### Task 12: CPO Traceability Streamlit tab

**Files:**
- Create: `dsi_demo/tabs/cpo_traceability_tab.py`

- [ ] **Step 1: Write the tab**

```python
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
```

- [ ] **Step 2: Verify syntax**

Run: `python -c "import ast; ast.parse(open('dsi_demo/tabs/cpo_traceability_tab.py').read()); print('syntax OK')"`
Expected: `syntax OK`

- [ ] **Step 3: Commit**

```bash
git add dsi_demo/tabs/cpo_traceability_tab.py
git commit -m "feat(dsi): add CPO Traceability Streamlit tab"
```

---

## Sprint 3 — Use Case 3: Port, Stockpile & Vessel Monitoring

### Task 13: Stockpile activity scoring + analyzer wrapper

**Files:**
- Modify: `dsi_demo/dsi_analysis.py`
- Modify: `dsi_demo/tests/test_dsi_analysis.py`

- [ ] **Step 1: Add the failing tests**

Append to `dsi_demo/tests/test_dsi_analysis.py`:

```python
from dsi_demo.dsi_analysis import _score_stockpile_activity


def test_score_stockpile_activity_detects_accumulation():
    lulc_t0 = np.zeros((10, 10), dtype=np.int64)
    lulc_t0[0:2, :] = 8
    lulc_t1 = np.zeros((10, 10), dtype=np.int64)
    lulc_t1[0:4, :] = 8
    port_boundary = np.ones((10, 10), dtype=bool)

    result = _score_stockpile_activity(lulc_t0, lulc_t1, port_boundary)
    assert result["delta_ha"] == pytest.approx(0.2)
    assert result["activity"] == "ACCUMULATION"


def test_score_stockpile_activity_detects_depletion():
    lulc_t0 = np.full((10, 10), 8, dtype=np.int64)
    lulc_t1 = np.zeros((10, 10), dtype=np.int64)
    port_boundary = np.ones((10, 10), dtype=bool)

    result = _score_stockpile_activity(lulc_t0, lulc_t1, port_boundary)
    assert result["delta_ha"] < 0
    assert result["activity"] == "DEPLETION (likely shipment)"
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: FAIL — `ImportError: cannot import name '_score_stockpile_activity'`

- [ ] **Step 3: Add the pure function and analyzer method**

Add to imports at the top of `dsi_analysis.py`:

```python
from dsi_demo.change_detection import compute_class_area_delta
```

Add near the other `_score_*` functions:

```python
def _score_stockpile_activity(lulc_t0, lulc_t1, port_boundary_mask, stockpile_class=8):
    """
    Track coal stockpile footprint change at an export terminal as a proxy
    for loading/shipment activity.

    NOTE: TerraMind's 10m resolution cannot resolve individual vessels or
    discrete stockpile piles. This is an area-based proxy (bare-ground extent
    within the port boundary), not vessel detection — flagged in the UI too.
    """
    delta = compute_class_area_delta(
        lulc_t0, lulc_t1, stockpile_class, PIXEL_AREA_HA, region_mask=port_boundary_mask
    )
    if delta["delta_ha"] > 0:
        activity = "ACCUMULATION"
    elif delta["delta_ha"] < 0:
        activity = "DEPLETION (likely shipment)"
    else:
        activity = "NO_CHANGE"

    return {**delta, "activity": activity}
```

Add to `DSITerraMindAnalyzer`:

```python
    def analyze_stockpile_activity(self, input_t0, input_t1, port_boundary_mask):
        """Generate bitemporal LULC and score stockpile area change (Task 13)."""
        generated_t0, generated_t1 = self.generate_pair(input_t0, input_t1, output_modalities=["LULC"])
        lulc_t0 = _extract_lulc_classes(generated_t0["LULC"])
        lulc_t1 = _extract_lulc_classes(generated_t1["LULC"])

        result = _score_stockpile_activity(lulc_t0, lulc_t1, port_boundary_mask)
        result["lulc_t0"] = generated_t0["LULC"]
        result["lulc_t1"] = generated_t1["LULC"]
        return result
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: 6 passed

- [ ] **Step 5: Manually verify against real data**

```bash
python -c "
from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_analysis import DSITerraMindAnalyzer

t0, t1 = load_bitemporal_tensors('Tarahan Coal Export Terminal')
mask = load_boundary_mask('Tarahan Coal Export Terminal')
analyzer = DSITerraMindAnalyzer(model_size='base')
result = analyzer.analyze_stockpile_activity(t0, t1, mask)
print({k: v for k, v in result.items() if 'lulc' not in k})
"
```

Expected: prints `area_t0_ha`, `area_t1_ha`, `delta_ha`, `delta_pct`, `activity`.

- [ ] **Step 6: Commit**

```bash
git add dsi_demo/dsi_analysis.py dsi_demo/tests/test_dsi_analysis.py
git commit -m "feat(dsi): add stockpile activity scoring for port monitoring"
```

---

### Task 14: Port & Stockpile Streamlit tab

**Files:**
- Create: `dsi_demo/tabs/port_stockpile_tab.py`

- [ ] **Step 1: Write the tab**

```python
"""Streamlit tab: Port, Stockpile & Vessel Monitoring."""
import streamlit as st

from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_config import DSI_SITES


def render(analyzer):
    st.header("Port, Stockpile & Vessel Monitoring")
    st.info(
        "TerraMind's 10m resolution cannot resolve individual vessels or discrete "
        "stockpile piles. This tab shows an **area-based proxy** — bare-ground "
        "footprint change within the port boundary — not vessel-level detection. "
        "Full vessel tracking would need a very-high-resolution source (Planet, "
        "Maxar) layered on top."
    )

    port_sites = {k: v for k, v in DSI_SITES.items() if v["type"] == "Coal Export Port"}
    site_name = st.selectbox("Port", list(port_sites.keys()), key="port_site")

    if st.button("Run Stockpile Analysis", key="port_run"):
        with st.spinner("Generating bitemporal land-cover classification..."):
            t0_tensor, t1_tensor = load_bitemporal_tensors(site_name)
            mask = load_boundary_mask(site_name)
            result = analyzer.analyze_stockpile_activity(t0_tensor, t1_tensor, mask)
        st.session_state["port_result"] = result

    result = st.session_state.get("port_result")
    if result:
        col1, col2, col3 = st.columns(3)
        col1.metric("Stockpile area (T0)", f"{result['area_t0_ha']:.2f} ha")
        col2.metric("Stockpile area (T1)", f"{result['area_t1_ha']:.2f} ha")
        col3.metric("Change", f"{result['delta_ha']:+.2f} ha ({result['delta_pct']:+.1f}%)")
        st.write(f"**Activity signal:** {result['activity']}")
```

- [ ] **Step 2: Verify syntax**

Run: `python -c "import ast; ast.parse(open('dsi_demo/tabs/port_stockpile_tab.py').read()); print('syntax OK')"`
Expected: `syntax OK`

- [ ] **Step 3: Commit**

```bash
git add dsi_demo/tabs/port_stockpile_tab.py
git commit -m "feat(dsi): add Port & Stockpile Streamlit tab"
```

---

## Sprint 4 — Use Case 4: Concession Compliance & Illegal-Activity Detection

### Task 15: Concession compliance scoring + analyzer wrapper

**Files:**
- Modify: `dsi_demo/dsi_analysis.py`
- Modify: `dsi_demo/tests/test_dsi_analysis.py`

- [ ] **Step 1: Add the failing test**

Append to `dsi_demo/tests/test_dsi_analysis.py`:

```python
from dsi_demo.dsi_analysis import _score_concession_compliance


def test_score_concession_compliance_detects_excursion():
    lulc = np.zeros((10, 10), dtype=np.int64)
    lulc[0:6, 0:1] = 8  # disturbed (Bare Ground) column, rows 0-5
    boundary = np.zeros((10, 10), dtype=bool)
    boundary[0:4, :] = True  # boundary only covers rows 0-3

    result = _score_concession_compliance(lulc, boundary)
    assert result["outside_ha"] == pytest.approx(0.02)  # rows 4-5, col 0 -> 2 px
    assert result["risk_category"] in {"LOW", "MODERATE", "HIGH", "CRITICAL"}


def test_score_concession_compliance_no_disturbance_is_low_risk():
    lulc = np.full((10, 10), 2, dtype=np.int64)  # all Trees, nothing disturbed
    boundary = np.ones((10, 10), dtype=bool)

    result = _score_concession_compliance(lulc, boundary)
    assert result["outside_ha"] == 0.0
    assert result["risk_category"] == "LOW"
```

- [ ] **Step 2: Run to verify failure**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: FAIL — `ImportError: cannot import name '_score_concession_compliance'`

- [ ] **Step 3: Add the pure function and analyzer method**

Add to imports at the top of `dsi_analysis.py`:

```python
from dsi_demo.composite_score import (
    compute_boundary_excursion, compute_composite_risk, compute_disturbance_pressure,
)
```

Add near the other `_score_*` functions:

```python
def _score_concession_compliance(lulc_current, concession_boundary_mask, weights=None):
    """
    Detect disturbance outside a licensed concession/estate boundary and fuse
    it with a proximity-pressure map into a composite compliance risk score.
    """
    disturbed_mask = np.isin(lulc_current, list(DISTURBANCE_CLASSES))
    excursion = compute_boundary_excursion(disturbed_mask, concession_boundary_mask, PIXEL_AREA_HA)

    pressure_map = compute_disturbance_pressure(excursion["excursion_mask"])
    excursion_score_map = np.where(excursion["excursion_mask"], 100.0, 0.0).astype(np.float32)

    composite = compute_composite_risk(
        {"excursion": excursion_score_map, "disturbance_pressure": pressure_map},
        weights or {"excursion": 0.6, "disturbance_pressure": 0.4},
    )

    return {
        **excursion,
        "composite_map": composite["composite_map"],
        "risk_category": composite["risk_category"],
    }
```

Add to `DSITerraMindAnalyzer`:

```python
    def analyze_concession_compliance(self, input_current, concession_boundary_mask, weights=None):
        """Generate current LULC and score boundary compliance risk (Task 15)."""
        generated = self.generate(input_current, output_modalities=["LULC"])
        lulc_current = _extract_lulc_classes(generated["LULC"])

        result = _score_concession_compliance(lulc_current, concession_boundary_mask, weights)
        result["lulc_current"] = generated["LULC"]
        return result
```

- [ ] **Step 4: Run to verify pass**

Run: `pytest dsi_demo/tests/test_dsi_analysis.py -v`
Expected: 8 passed

- [ ] **Step 5: Manually verify against real data**

```bash
python -c "
from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_analysis import DSITerraMindAnalyzer

_, t1 = load_bitemporal_tensors('Adaro Coal Concession (Tabalong)')
mask = load_boundary_mask('Adaro Coal Concession (Tabalong)')
analyzer = DSITerraMindAnalyzer(model_size='base')
result = analyzer.analyze_concession_compliance(t1, mask)
print({k: v for k, v in result.items() if 'mask' not in k and 'lulc' not in k})
"
```

Expected: prints `inside_ha`, `outside_ha`, `outside_pct`, `risk_category`.

- [ ] **Step 6: Commit**

```bash
git add dsi_demo/dsi_analysis.py dsi_demo/tests/test_dsi_analysis.py
git commit -m "feat(dsi): add concession compliance scoring for illegal-activity detection"
```

---

### Task 16: Concession Compliance Streamlit tab

**Files:**
- Create: `dsi_demo/tabs/concession_compliance_tab.py`

- [ ] **Step 1: Write the tab**

```python
"""Streamlit tab: Concession Compliance & Illegal-Activity Detection."""
import streamlit as st

from dsi_demo.data_loader import load_bitemporal_tensors, load_boundary_mask
from dsi_demo.dsi_analysis import lulc_to_rgb
from dsi_demo.dsi_config import DSI_SITES


def render(analyzer):
    st.header("Concession Compliance & Illegal-Activity Detection")
    st.caption(
        "Flags disturbance outside a licensed concession or estate boundary. "
        "TerraMind's Sentinel-1 SAR support lets this run through cloud cover, "
        "which matters in Indonesia where optical imagery is often unusable for months."
    )

    compliance_sites = {
        k: v for k, v in DSI_SITES.items()
        if v["type"] in ("Coal Mining Concession", "Oil Palm Estate")
    }
    site_name = st.selectbox("Concession / Estate", list(compliance_sites.keys()), key="cc_site")

    if st.button("Run Compliance Check", key="cc_run"):
        with st.spinner("Generating current land-cover classification..."):
            _, t1_tensor = load_bitemporal_tensors(site_name)
            mask = load_boundary_mask(site_name)
            result = analyzer.analyze_concession_compliance(t1_tensor, mask)
        st.session_state["cc_result"] = result

    result = st.session_state.get("cc_result")
    if result:
        col1, col2, col3 = st.columns(3)
        col1.metric("Disturbance inside boundary", f"{result['inside_ha']:.2f} ha")
        col2.metric("Disturbance outside boundary", f"{result['outside_ha']:.2f} ha")
        col3.metric("Risk category", result["risk_category"])

        if result["outside_ha"] > 0:
            st.error(
                f"EXCURSION DETECTED: {result['outside_ha']:.2f} ha of disturbed land "
                f"({result['outside_pct']:.1f}% of total disturbance) falls outside the "
                f"licensed boundary."
            )
        else:
            st.success("No disturbance detected outside the licensed boundary.")

        st.image(lulc_to_rgb(result["lulc_current"]), caption="Current land cover", use_container_width=True)
```

- [ ] **Step 2: Verify syntax**

Run: `python -c "import ast; ast.parse(open('dsi_demo/tabs/concession_compliance_tab.py').read()); print('syntax OK')"`
Expected: `syntax OK`

- [ ] **Step 3: Commit**

```bash
git add dsi_demo/tabs/concession_compliance_tab.py
git commit -m "feat(dsi): add Concession Compliance Streamlit tab"
```

---

## Sprint 5 — Use Case 5: National Supply Forecasting

### Task 17: Supply forecasting scaffold

**Files:**
- Create: `dsi_demo/forecast.py`
- Test: `dsi_demo/tests/test_forecast.py`

This module consumes aggregated time series (from Task 5's synthetic data, or the real footprint/stockpile stats the other 4 use cases produce over time) — it does no imagery inference itself.

- [ ] **Step 1: Write the failing tests**

```python
# dsi_demo/tests/test_forecast.py
import pytest

from dsi_demo.forecast import build_supply_time_series, forecast_supply


def test_build_supply_time_series_sorts_by_month():
    records = [
        {"month": "2026-03", "value": 30.0},
        {"month": "2026-01", "value": 10.0},
        {"month": "2026-02", "value": 20.0},
    ]
    result = build_supply_time_series(records)
    assert result["months"] == ["2026-01", "2026-02", "2026-03"]
    assert result["values"] == [10.0, 20.0, 30.0]


def test_build_supply_time_series_rejects_empty():
    with pytest.raises(ValueError):
        build_supply_time_series([])


def test_forecast_supply_extrapolates_linear_trend():
    history = {"months": ["2026-01", "2026-02", "2026-03"], "values": [10.0, 20.0, 30.0]}
    result = forecast_supply(history, horizon_months=2)
    assert result["trend_slope"] == pytest.approx(10.0)
    assert result["forecast"] == [pytest.approx(40.0), pytest.approx(50.0)]
    assert result["months"] == ["+1", "+2"]


def test_forecast_supply_requires_minimum_history():
    with pytest.raises(ValueError):
        forecast_supply({"months": ["2026-01", "2026-02"], "values": [10.0, 20.0]})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest dsi_demo/tests/test_forecast.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dsi_demo.forecast'`

- [ ] **Step 3: Implement `forecast.py`**

```python
"""
Lightweight supply-forecasting scaffold for DSI's national CPO/coal supply
outlook. Consumes TerraMind-derived footprint/stockpile time series (from the
Use Case 1 and Use Case 3 analysis functions) rather than raw imagery — this
module contains no imagery inference itself.

NOTE: no real DSI production history exists for this build (see plan scope).
forecast_supply() fits a simple trend model on whatever historical series
it's given; swapping in real monthly production data requires no code
change, only a different `history` argument.
"""
import numpy as np


def build_supply_time_series(monthly_records):
    """
    Aggregate a list of monthly observations into a sorted time series.

    Args:
        monthly_records: list of dicts, each {"month": "YYYY-MM", "value": float}

    Returns:
        dict with sorted "months" (list[str]) and "values" (list[float])
    """
    if not monthly_records:
        raise ValueError("monthly_records must not be empty")

    ordered = sorted(monthly_records, key=lambda r: r["month"])
    return {
        "months": [r["month"] for r in ordered],
        "values": [float(r["value"]) for r in ordered],
    }


def forecast_supply(history, horizon_months=3):
    """
    Simple linear-trend forecast.

    Args:
        history: dict as returned by build_supply_time_series (needs >= 3 points)
        horizon_months: number of future months to forecast

    Returns:
        dict with "months" (generic "+1".."+N" labels — synthetic data has no
        guaranteed calendar continuity), "forecast" (list[float]),
        "trend_slope" (float, value change per month)
    """
    values = history["values"]
    if len(values) < 3:
        raise ValueError("forecast_supply requires at least 3 historical points")

    x = np.arange(len(values))
    slope, intercept = np.polyfit(x, values, 1)

    forecast = []
    for h in range(1, horizon_months + 1):
        forecast.append(round(float(slope * (len(values) - 1 + h) + intercept), 2))

    return {
        "months": [f"+{h}" for h in range(1, horizon_months + 1)],
        "forecast": forecast,
        "trend_slope": round(float(slope), 3),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest dsi_demo/tests/test_forecast.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add dsi_demo/forecast.py dsi_demo/tests/test_forecast.py
git commit -m "feat(dsi): add supply forecasting scaffold"
```

---

### Task 18: Supply Forecast Streamlit tab

**Files:**
- Create: `dsi_demo/tabs/supply_forecast_tab.py`

- [ ] **Step 1: Write the tab**

```python
"""Streamlit tab: National Supply Forecasting."""
import json
import os

import streamlit as st

from dsi_demo.forecast import build_supply_time_series, forecast_supply

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "demo_data", "dsi")
EXPORT_DATA_PATH = os.path.join(DATA_DIR, "synthetic_export_data.json")

SERIES_LABELS = {
    "kideco_paser": "Kideco Coal Concession — footprint growth (ha/mo)",
    "adaro_tabalong": "Adaro Coal Concession — footprint growth (ha/mo)",
    "tarahan_terminal": "Tarahan Terminal — stockpile area (ha)",
}


@st.cache_data
def load_series_options():
    with open(EXPORT_DATA_PATH) as f:
        payload = json.load(f)
    series = {}
    series.update(payload.get("historical_monthly_footprint_ha", {}))
    series.update(payload.get("historical_monthly_stockpile_ha", {}))
    return series


def render(analyzer):
    st.header("National Supply Forecasting")
    st.warning(
        "Illustrative only: no real DSI production history exists yet. This "
        "forecasts a synthetic historical series with a simple trend model. "
        "Swapping in real monthly production data requires no code change."
    )

    series_data = load_series_options()
    slug = st.selectbox(
        "Series", list(series_data.keys()), format_func=lambda s: SERIES_LABELS.get(s, s), key="fc_series"
    )
    horizon = st.slider("Forecast horizon (months)", min_value=1, max_value=6, value=3, key="fc_horizon")

    if st.button("Run Forecast", key="fc_run"):
        history = build_supply_time_series(series_data[slug])
        forecast = forecast_supply(history, horizon_months=horizon)
        st.session_state["fc_history"] = history
        st.session_state["fc_forecast"] = forecast

    history = st.session_state.get("fc_history")
    forecast = st.session_state.get("fc_forecast")
    if history and forecast:
        st.line_chart({"historical": history["values"] + [None] * horizon})
        col1, col2 = st.columns(2)
        col1.metric("Trend", f"{forecast['trend_slope']:+.2f} / month")
        col2.metric(f"+{horizon} month forecast", f"{forecast['forecast'][-1]:.2f}")
        st.write("Forecast values:", dict(zip(forecast["months"], forecast["forecast"])))
```

- [ ] **Step 2: Verify syntax**

Run: `python -c "import ast; ast.parse(open('dsi_demo/tabs/supply_forecast_tab.py').read()); print('syntax OK')"`
Expected: `syntax OK`

- [ ] **Step 3: Commit**

```bash
git add dsi_demo/tabs/supply_forecast_tab.py
git commit -m "feat(dsi): add Supply Forecast Streamlit tab"
```

---

## Sprint 6 — Integration & Deployment

### Task 19: Assemble the DSI Streamlit app

**Files:**
- Create: `dsi_demo/app.py`

Wires all 5 tabs plus an Overview and About tab, following `pln_demo/app.py`'s page-config/session-state/sidebar pattern.

- [ ] **Step 1: Write `app.py`**

```python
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
```

- [ ] **Step 2: Run the app and manually verify each tab**

Run: `streamlit run dsi_demo/app.py`

Expected checklist (requires Task 6's downloaded demo data):
- Overview tab lists all 5 `DSI_SITES` and all 5 `DSI_USE_CASES`
- Clicking "Load / Reload Model" in the sidebar succeeds and shows the device
- Export Verification tab: select a coal site, run, see flagged/not-flagged metrics
- CPO Traceability tab: select an estate, run, see COMPLIANT/NON_COMPLIANT
- Port & Stockpile tab: select the port, run, see accumulation/depletion signal
- Concession Compliance tab: select a concession, run, see inside/outside disturbance metrics
- Supply Forecast tab: select a series, run, see a forecast chart (works without the model loaded)
- No unhandled exceptions in the Streamlit console for any tab

- [ ] **Step 3: Commit**

```bash
git add dsi_demo/app.py
git commit -m "feat(dsi): assemble integrated DSI Streamlit dashboard"
```

---

### Task 20: HF Spaces deployment + demo guide

**Files:**
- Create: `deploy/hf-spaces-dsi/Dockerfile`
- Create: `deploy/hf-spaces-dsi/requirements.txt`
- Create: `deploy/hf-spaces-dsi/.streamlit/config.toml`
- Create: `deploy/hf-spaces-dsi/README.md`
- Create: `.github/workflows/deploy-hf-spaces-dsi.yml`
- Create: `dsi_demo/DEMO_GUIDE.md`

Mirrors `deploy/hf-spaces/` and `.github/workflows/deploy-hf-spaces.yml`, retargeted at `dsi_demo/`.

- [ ] **Step 1: Write `deploy/hf-spaces-dsi/Dockerfile`**

```dockerfile
FROM python:3.12-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin libgdal-dev libgeos-dev libproj-dev libspatialindex-dev \
    gcc g++ git \
    && rm -rf /var/lib/apt/lists/*

ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

WORKDIR /app

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

ENV STREAMLIT_SERVER_PORT=7860
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 7860

CMD ["streamlit", "run", "dsi_demo/app.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
```

- [ ] **Step 2: Write `deploy/hf-spaces-dsi/requirements.txt`**

```text
# DSI TerraMind Demo - Hugging Face Spaces
# Note: torch is installed separately in Dockerfile (CPU-only wheel)

terratorch==1.1
diffusers==0.30.0
streamlit>=1.32.0
matplotlib>=3.8.0
numpy>=1.24.0,<2.0.0
rasterio>=1.3.0
geopandas>=1.0.0
shapely>=2.0.0
scipy>=1.11.0
pyproj>=3.5.0
pystac-client>=0.7.0
Pillow>=10.0.0
pytest>=8.0.0
```

- [ ] **Step 3: Write `deploy/hf-spaces-dsi/.streamlit/config.toml`**

```toml
[server]
headless = true
enableCORS = false
enableXsrfProtection = false

[browser]
gatherUsageStats = false

[theme]
primaryColor = "#1a5276"
```

- [ ] **Step 4: Write `deploy/hf-spaces-dsi/README.md`**

```markdown
---
title: DSI TerraMind Export Verification
emoji: 🛰️
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# DSI TerraMind Export Verification

Satellite-independent verification of coal and CPO exports for Indonesia's
DSI export-governance body, built on IBM/ESA's TerraMind Earth-observation
foundation model.

Five use cases: production/export fraud verification, deforestation-free CPO
traceability, port/stockpile monitoring, concession compliance & illegal-
activity detection, and national supply forecasting.

All site data is public/synthetic — no DSI-internal records are used in this demo.
```

- [ ] **Step 5: Write `.github/workflows/deploy-hf-spaces-dsi.yml`**

```yaml
name: Deploy DSI Demo to Hugging Face Spaces

on:
  push:
    branches:
      - main
    paths:
      - 'dsi_demo/**'
      - 'demo_data/dsi/**'
      - 'deploy/hf-spaces-dsi/**'
  workflow_dispatch:

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout GitHub repo
        uses: actions/checkout@v4
        with:
          fetch-depth: 0
          lfs: true

      - name: Setup deployment files
        run: |
          mkdir -p /tmp/hf-deploy-dsi/.streamlit
          cp deploy/hf-spaces-dsi/Dockerfile /tmp/hf-deploy-dsi/
          cp deploy/hf-spaces-dsi/requirements.txt /tmp/hf-deploy-dsi/
          cp deploy/hf-spaces-dsi/README.md /tmp/hf-deploy-dsi/
          cp deploy/hf-spaces-dsi/.streamlit/config.toml /tmp/hf-deploy-dsi/.streamlit/

          cp -r dsi_demo /tmp/hf-deploy-dsi/
          rm -rf /tmp/hf-deploy-dsi/dsi_demo/__pycache__
          find /tmp/hf-deploy-dsi/dsi_demo -name "__pycache__" -exec rm -rf {} + || true

          mkdir -p /tmp/hf-deploy-dsi/demo_data/dsi
          cp demo_data/dsi/*.tif /tmp/hf-deploy-dsi/demo_data/dsi/ 2>/dev/null || true
          cp demo_data/dsi/synthetic_export_data.json /tmp/hf-deploy-dsi/demo_data/dsi/

          echo "=== Deployment staging ready ==="
          find /tmp/hf-deploy-dsi -type f | wc -l | xargs echo "Total files:"

      - name: Push to Hugging Face Spaces
        env:
          HF_TOKEN: ${{ secrets.HF_TOKEN }}
        run: |
          pip install huggingface_hub
          python - <<'PYEOF'
          import os
          from huggingface_hub import HfApi

          api = HfApi(token=os.environ["HF_TOKEN"])
          api.upload_folder(
              folder_path="/tmp/hf-deploy-dsi",
              repo_id="kuntumseroja/dsi-terramind-demo",
              repo_type="space",
              commit_message=f"Auto-deploy from GitHub (commit: {os.environ.get('GITHUB_SHA', 'unknown')[:8]})",
              delete_patterns=["*"],
          )
          print("Deployed to https://huggingface.co/spaces/kuntumseroja/dsi-terramind-demo")
          PYEOF
```

Note: `repo_id` uses the `kuntumseroja/...` namespace consistent with the manual `deploy/deploy_to_hf.sh` script for `pln_demo`, since the existing GitHub Action's `terancammuda/terajana-demo` target and the manual script's `kuntumseroja/terajana-demo` target disagree — confirm the actual intended HF namespace before the first real deploy.

- [ ] **Step 6: Write `dsi_demo/DEMO_GUIDE.md`**

```markdown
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
  boundary data is used.
- Port/stockpile monitoring is an area-based proxy — TerraMind's 10m
  resolution cannot resolve individual vessels or discrete stockpile piles.
- Supply forecasting has no real production history to fine-tune against yet.
- Yield factors (tonnes/hectare) in Export Verification are illustrative
  defaults, not commodity- or geology-specific calibrated values.

## Running locally

```bash
pip install -r deploy/hf-spaces-dsi/requirements.txt
python -m dsi_demo.generate_synthetic_dataset
python -m dsi_demo.download_dsi_data   # requires network access
streamlit run dsi_demo/app.py
```

## Proposed next steps

1. Replace synthetic boundaries/export volumes with real DSI concession,
   estate, and port data once available.
2. Calibrate yield factors per commodity/geology with DSI's domain experts.
3. Fine-tune a TerraMind regression head on real monthly production data for
   Supply Forecasting (Task 17's scaffold accepts this with no code change).
4. Integrate a very-high-resolution imagery source (Planet/Maxar) for actual
   vessel-level detection in Port & Stockpile monitoring.
5. Expand `DSI_SITES` coverage to DSI's full concession/estate/port registry.
```

- [ ] **Step 7: Run the full test suite one last time**

Run: `pytest dsi_demo/tests/ -v`
Expected: all tests pass (21 total: 7 change_detection + 7 composite_score + 2 boundary_utils + 4 forecast + 8 dsi_analysis — some pure functions gained tests across Tasks 8/11/13/15, giving `test_dsi_analysis.py` 8 tests total)

- [ ] **Step 8: Commit**

```bash
git add deploy/hf-spaces-dsi/ .github/workflows/deploy-hf-spaces-dsi.yml dsi_demo/DEMO_GUIDE.md
git commit -m "feat(dsi): add HF Spaces deployment config and demo guide"
```

---

## Post-plan cleanup (not part of the sprints above, flag to the user before doing)

The repo's working tree has untracked debris unrelated to this plan: `.DS_Store` files, `venv/`, `terragrid/__pycache__/`, a stray `"DEMO_GUIDE copy.pdf"`, and the root-level `Meeting_Minutes_...docx`. Consider a `.gitignore` pass (`*.DS_Store`, `venv/`, `__pycache__/`) separately from this feature work — don't fold it into the DSI commits above.
