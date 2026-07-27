# DSI Geospatial Risk Command Center Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `dsi_command_center/`, a TerraMind-powered geospatial risk dashboard for Danantara Sumber Daya Indonesia covering disaster-corridor early warning, land-use change monitoring, and port bottleneck early warning across CPO, Coal, and Ferro Alloy — rendered on a large command-center or meeting-room display.

**Architecture:** Two components that never run at the same time. A slow offline Python pipeline reads a checked-in registry of assets/corridors/hazards, downloads Sentinel-2 + Sentinel-1 imagery, runs TerraMind inference, scores three use cases, and writes exactly one `wall.json` plus a folder of PNG tiles. A dependency-free static HTML/CSS/JS wall app renders that JSON. The wall never computes and never calls TerraMind, which is what makes it instant, reproducible, and functional offline on a laptop with no GPU.

**Tech Stack:** Python 3.12, `terratorch` 1.1 (TerraMind registry), `torch`, `rasterio`, `geopandas`/`shapely`, `pystac-client` (Element84 earth-search STAC), `scipy`, `PyYAML` (new), `jsonschema` (new), `Pillow`, `pytest`. Wall app: vanilla HTML/CSS/JS, no framework, no build step.

**Spec:** `docs/superpowers/specs/2026-07-27-dsi-command-center-design.md`

## Global Constraints

- **Language:** English only. All UI copy, labels, and alerts in English.
- **No emoji anywhere** — in code, UI, or commit messages. Monoline SVG pictograms only, matching the existing design system in `dsi_demo/theme.py`.
- **Carbon Gray-100 dark tokens only** (dark-theme variants, NOT the light-theme values in `dsi_demo/theme.py`): `ui-background #161616`, `ui-01 #262626`, `ui-03 #393939`, `text-01 #f4f4f4`, `text-02 #c6c6c6`, `text-helper #8d8d8d`, `interactive #4589FF`, `support-error #FA4D56`, `support-warning #F1C21B`, `support-success #42BE65`.
- **Minimum on-screen font size is 20px at 1920px width.** Nothing goes below it.
- **Status is never encoded by colour alone.** Every status indicator carries a text label.
- **Every monetary figure carries the string** `Illustrative scenario · not audited actual savings.`
- **Three status levels only:** `high`, `medium`, `clear`. No other values.
- **Three commodities only:** `coal`, `cpo`, `ferro_alloy`. No other values.
- **Five hazard types only:** `flood`, `landslide`, `wildfire`, `volcanic`, `seismic`.
- **Four segment modes only:** `road`, `rail`, `barge`, `sea`.
- **All registry coordinates are EPSG:4326** (lon, lat order in GeoJSON).
- **Pure scorers do no I/O.** Modules under `dsi_command_center/core/` and `dsi_command_center/usecases/` must not read files, call the network, or import `torch`/`terratorch`.
- **Never import `dsi_demo` from `dsi_command_center`,** and never the reverse. Shared code lives in `geo_core/`.
- `wall/data/` **is committed to git.** It is the demo artifact.
- **Use the repo's virtualenv interpreter: `venv/bin/python`.** The bare `python` on this machine is Homebrew 3.14 and has none of the geospatial dependencies. Every command in this plan written as `python ...` means `venv/bin/python ...`, and every `pip install` means `venv/bin/pip install`.
- Run tests from the repo root so the repo root is on `sys.path`: `venv/bin/python -m pytest <paths> -q`.
- **Baseline before any work: `venv/bin/python -m pytest dsi_demo/tests -q` reports 28 passed.** That count must never drop.

---

## File Structure

| File | Responsibility |
|---|---|
| `geo_core/change_detection.py` | Bitemporal LULC diffs (moved from `dsi_demo/`) |
| `geo_core/composite_score.py` | Weighted mask fusion (moved) |
| `geo_core/boundary_utils.py` | GeoJSON polygon to raster mask (moved) |
| `geo_core/sar_ingest.py` | Sentinel-1 GRD STAC download (moved) |
| `dsi_command_center/core/models.py` | Frozen dataclasses for registry entities |
| `dsi_command_center/core/registry.py` | Load, validate, and hash the registry |
| `dsi_command_center/core/status.py` | Score-to-status mapping, shared by all three use cases |
| `dsi_command_center/core/corridor_graph.py` | Hazard intersection and corridor exposure propagation |
| `dsi_command_center/core/value_at_risk.py` | Parametric value-at-risk, pure |
| `dsi_command_center/usecases/uc1_disaster_corridor.py` | Use case 1 scorer |
| `dsi_command_center/usecases/uc2_landuse_change.py` | Use case 2 scorer |
| `dsi_command_center/usecases/uc3_port_bottleneck.py` | Use case 3 scorer |
| `dsi_command_center/pipeline/fetch_imagery.py` | Bitemporal S2 + S1 download per asset |
| `dsi_command_center/pipeline/analyze.py` | TerraMind inference, raster metrics extraction |
| `dsi_command_center/pipeline/render_tiles.py` | PNG tile rendering |
| `dsi_command_center/pipeline/build_scenes.py` | Assemble and validate `wall.json` |
| `dsi_command_center/pipeline/build.py` | CLI entrypoint |
| `dsi_command_center/pipeline/wall_schema.json` | JSON Schema contract for `wall.json` |
| `dsi_command_center/wall/tokens.css` | Carbon dark colour and type tokens |
| `dsi_command_center/wall/styles.css` | Layout, scenes, tiles, lightbox |
| `dsi_command_center/wall/index.html` | Static shell |
| `dsi_command_center/wall/app.js` | Scene engine, modes, keyboard, rendering |

---

## Sprint 0 — Shared foundation

### Task 1: Extract `geo_core/` from `dsi_demo/`

**Files:**
- Create: `geo_core/__init__.py`, `geo_core/tests/__init__.py`
- Move: `dsi_demo/change_detection.py` → `geo_core/change_detection.py`
- Move: `dsi_demo/composite_score.py` → `geo_core/composite_score.py`
- Move: `dsi_demo/boundary_utils.py` → `geo_core/boundary_utils.py`
- Move: `dsi_demo/sar_ingest.py` → `geo_core/sar_ingest.py`
- Move: `dsi_demo/tests/test_change_detection.py` → `geo_core/tests/test_change_detection.py`
- Move: `dsi_demo/tests/test_composite_score.py` → `geo_core/tests/test_composite_score.py`
- Move: `dsi_demo/tests/test_boundary_utils.py` → `geo_core/tests/test_boundary_utils.py`
- Modify: `dsi_demo/data_loader.py:9`, `dsi_demo/dsi_analysis.py:16`, `dsi_demo/dsi_analysis.py:21`, `dsi_demo/download_dsi_data.py:22`

**Interfaces:**
- Consumes: nothing.
- Produces: `geo_core.change_detection.compute_footprint_growth(lulc_t0, lulc_t1, pixel_area_ha, disturbance_classes) -> dict` with keys `baseline_disturbed_ha`, `current_disturbed_ha`, `growth_ha`, `growth_pct`, `new_disturbance_mask`; `compute_forest_loss(lulc_baseline, lulc_current, pixel_area_ha, forest_class) -> dict` with keys `baseline_forest_ha`, `current_forest_ha`, `forest_loss_ha`, `forest_loss_pct`, `deforestation_mask`; `compute_class_area_delta(lulc_t0, lulc_t1, class_id, pixel_area_ha, region_mask=None) -> dict` with keys `area_t0_ha`, `area_t1_ha`, `delta_ha`, `delta_pct`. `geo_core.composite_score.compute_disturbance_pressure(disturbance_mask) -> np.ndarray` (float32, 0–100); `compute_boundary_excursion(disturbance_mask, boundary_mask, pixel_area_ha) -> dict` with keys `inside_ha`, `outside_ha`, `outside_pct`, `excursion_mask`; `compute_composite_risk(components, weights) -> dict` with keys `composite_map`, `mean`, `risk_category`. `geo_core.boundary_utils.rasterize_boundary_mask(geojson_path, feature_id, transform, out_shape, dst_crs=None) -> np.ndarray` (bool). `geo_core.sar_ingest.fetch_sar_tile(lat, lon, date_range, output_path)`.

- [ ] **Step 1: Record the current test baseline**

Run: `venv/bin/python -m pytest dsi_demo/tests -q`
Expected: `28 passed`. That count must not drop.

- [ ] **Step 2: Create the package directories**

```bash
mkdir -p geo_core/tests
touch geo_core/__init__.py geo_core/tests/__init__.py
```

- [ ] **Step 3: Move the four modules and three test files with git mv**

```bash
git mv dsi_demo/change_detection.py geo_core/change_detection.py
git mv dsi_demo/composite_score.py geo_core/composite_score.py
git mv dsi_demo/boundary_utils.py geo_core/boundary_utils.py
git mv dsi_demo/sar_ingest.py geo_core/sar_ingest.py
git mv dsi_demo/tests/test_change_detection.py geo_core/tests/test_change_detection.py
git mv dsi_demo/tests/test_composite_score.py geo_core/tests/test_composite_score.py
git mv dsi_demo/tests/test_boundary_utils.py geo_core/tests/test_boundary_utils.py
```

- [ ] **Step 4: Run the tests to verify they now fail**

Run: `venv/bin/python -m pytest geo_core/tests dsi_demo/tests -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_demo.change_detection'` (and similar for the others) — the imports still point at the old locations.

- [ ] **Step 5: Rewrite every import of the moved modules**

```bash
grep -rl "dsi_demo\.\(change_detection\|composite_score\|boundary_utils\|sar_ingest\)" \
  --include="*.py" dsi_demo geo_core \
  | xargs sed -i '' \
    -e 's/from dsi_demo\.change_detection/from geo_core.change_detection/' \
    -e 's/from dsi_demo\.composite_score/from geo_core.composite_score/' \
    -e 's/from dsi_demo\.boundary_utils/from geo_core.boundary_utils/' \
    -e 's/from dsi_demo\.sar_ingest/from geo_core.sar_ingest/'
```

Then confirm no stale references remain:

```bash
grep -rn "dsi_demo\.\(change_detection\|composite_score\|boundary_utils\|sar_ingest\)" --include="*.py" .
```

Expected: no output.

- [ ] **Step 6: Update the module docstring in `geo_core/composite_score.py`**

The first line currently names DSI use cases. Replace the docstring with:

```python
"""
Composite risk-score fusion, generalized from terragrid/iri.py's weighted
multi-component pattern (see `git show feature/terragrid-challenge:terragrid/iri.py`).
Domain-free: callers supply the component maps and their weights.
"""
```

- [ ] **Step 7: Run the full test suite to verify it passes**

Run: `venv/bin/python -m pytest geo_core/tests dsi_demo/tests -q`
Expected: PASS, with the same test count as Step 1.

- [ ] **Step 8: Verify the Streamlit app still imports**

Run: `venv/bin/python -c "import dsi_demo.dsi_analysis, dsi_demo.data_loader, dsi_demo.download_dsi_data; print('ok')"`
Expected: `ok`

- [ ] **Step 9: Add `geo_core/` to the existing DSI Docker build**

In `deploy/hf-spaces-dsi/Dockerfile`, find the line that copies `dsi_demo` and add a matching line for `geo_core` immediately before it. If the Dockerfile copies the whole repo, no change is needed — verify by reading the file first.

- [ ] **Step 10: Commit**

```bash
git add -A geo_core dsi_demo deploy/hf-spaces-dsi/Dockerfile
git commit -m "refactor: extract domain-free geo modules into geo_core package"
```

---

### Task 2: Registry data model and loader

**Files:**
- Create: `dsi_command_center/__init__.py`, `dsi_command_center/core/__init__.py`, `dsi_command_center/tests/__init__.py`
- Create: `dsi_command_center/core/models.py`
- Create: `dsi_command_center/core/registry.py`
- Test: `dsi_command_center/tests/test_registry.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `core.models.Asset`, `Segment`, `Corridor`, `HazardBand`, `Scenario`, `Registry` (all frozen dataclasses, fields as written below). `core.registry.load_registry(registry_dir: str) -> Registry`, `core.registry.RegistryError` (a `ValueError` subclass). `Registry.hash` is a 12-char hex digest of every registry file's bytes.

- [ ] **Step 1: Write the failing test**

```python
# dsi_command_center/tests/test_registry.py
import json
import os

import pytest

from dsi_command_center.core.registry import RegistryError, load_registry


def _write_registry(tmp_path, assets_extra=None, corridor_asset_ids=None):
    """Build a minimal but valid registry on disk; callers mutate it to test failures."""
    reg = tmp_path / "registry"
    (reg / "scenarios").mkdir(parents=True)

    features = [{
        "type": "Feature",
        "properties": {
            "id": "kideco_paser", "name": "Kideco - Paser", "commodity": "coal",
            "asset_type": "mine", "lon": 116.15, "lat": -1.6333,
            "throughput_tpd": 90000.0, "source": "public reference",
        },
        "geometry": {"type": "Polygon", "coordinates": [[
            [116.14, -1.64], [116.16, -1.64], [116.16, -1.62], [116.14, -1.62], [116.14, -1.64]]]},
    }]
    if assets_extra:
        features.extend(assets_extra)
    (reg / "assets.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "features": features}))

    (reg / "corridors.geojson").write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {
                "id": "barito_barge", "name": "Barito Barge", "commodity": "coal",
                "asset_ids": corridor_asset_ids if corridor_asset_ids is not None else ["kideco_paser"],
                "segments": [{"mode": "barge", "throughput_tpd": 90000.0,
                              "coordinates": [[116.14, -1.64], [116.20, -1.70]]}],
            },
            "geometry": None,
        }],
    }))

    (reg / "hazard_susceptibility.geojson").write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"hazard_type": "flood", "band": "high"},
            "geometry": {"type": "Polygon", "coordinates": [[
                [116.10, -1.70], [116.30, -1.70], [116.30, -1.60], [116.10, -1.60], [116.10, -1.70]]]},
        }],
    }))

    (reg / "scenarios" / "barito_flood.json").write_text(json.dumps({
        "id": "barito_flood", "name": "Barito Basin Flood", "hazard_type": "flood",
        "band": "high", "window": "2026-02-01/2026-02-28",
        "geometry": {"type": "Polygon", "coordinates": [[
            [116.10, -1.75], [116.35, -1.75], [116.35, -1.55], [116.10, -1.55], [116.10, -1.75]]]},
    }))

    (reg / "economics.yaml").write_text(
        "price_usd_per_tonne:\n"
        "  coal: [85, 130]\n"
        "disruption_days:\n"
        "  flood: {low: [0.5, 1], medium: [1, 3], high: [3, 7]}\n"
        "protection_uplift: [0.15, 0.30]\n"
        "corridor_weights: {max_segment: 0.7, mean_segment: 0.3}\n"
        "eo_gain: 0.4\n"
        "uc2_weights: {growth: 0.4, pressure: 0.2, excursion: 0.3, stress: 0.1}\n"
        "uc3_weights: {yard_change: 0.3, coastal_flood: 0.4, access: 0.3}\n"
        "change_disruption_days: {clear: [0, 0.5], medium: [0.5, 2], high: [2, 6]}\n"
        "bottleneck_disruption_days: {clear: [0, 1], medium: [1, 4], high: [4, 12]}\n"
    )
    return str(reg)


def test_loads_valid_registry(tmp_path):
    registry = load_registry(_write_registry(tmp_path))

    assert list(registry.assets) == ["kideco_paser"]
    assert registry.assets["kideco_paser"].commodity == "coal"
    assert registry.assets["kideco_paser"].throughput_tpd == 90000.0
    assert registry.corridors["barito_barge"].segments[0].mode == "barge"
    assert registry.hazards[0].hazard_type == "flood"
    assert registry.scenarios["barito_flood"].band == "high"
    assert registry.economics["protection_uplift"] == [0.15, 0.30]
    assert len(registry.hash) == 12


def test_hash_is_stable_and_content_sensitive(tmp_path):
    path_a = _write_registry(tmp_path / "a")
    path_b = _write_registry(tmp_path / "b")
    assert load_registry(path_a).hash == load_registry(path_b).hash

    with open(os.path.join(path_b, "economics.yaml"), "a") as fh:
        fh.write("\n# a comment changes the bytes\n")
    assert load_registry(path_a).hash != load_registry(path_b).hash


def test_rejects_corridor_referencing_unknown_asset(tmp_path):
    path = _write_registry(tmp_path, corridor_asset_ids=["ghost_mine"])
    with pytest.raises(RegistryError, match="unknown asset"):
        load_registry(path)


def test_rejects_unknown_commodity(tmp_path):
    bad = {
        "type": "Feature",
        "properties": {
            "id": "mystery", "name": "Mystery", "commodity": "unobtainium",
            "asset_type": "mine", "lon": 100.0, "lat": 0.0,
            "throughput_tpd": 1.0, "source": "test",
        },
        "geometry": {"type": "Polygon", "coordinates": [[
            [99.9, -0.1], [100.1, -0.1], [100.1, 0.1], [99.9, 0.1], [99.9, -0.1]]]},
    }
    with pytest.raises(RegistryError, match="commodity"):
        load_registry(_write_registry(tmp_path, assets_extra=[bad]))


def test_rejects_missing_price_for_present_commodity(tmp_path):
    path = _write_registry(tmp_path)
    with open(os.path.join(path, "economics.yaml"), "w") as fh:
        fh.write(
            "price_usd_per_tonne:\n  cpo: [700, 1100]\n"
            "disruption_days:\n  flood: {low: [0.5, 1], medium: [1, 3], high: [3, 7]}\n"
            "protection_uplift: [0.15, 0.30]\n"
            "corridor_weights: {max_segment: 0.7, mean_segment: 0.3}\n"
            "eo_gain: 0.4\n"
            "uc2_weights: {growth: 0.4, pressure: 0.2, excursion: 0.3, stress: 0.1}\n"
            "uc3_weights: {yard_change: 0.3, coastal_flood: 0.4, access: 0.3}\n"
            "change_disruption_days: {clear: [0, 0.5], medium: [0.5, 2], high: [2, 6]}\n"
            "bottleneck_disruption_days: {clear: [0, 1], medium: [1, 4], high: [4, 12]}\n"
        )
    with pytest.raises(RegistryError, match="no price"):
        load_registry(path)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_registry.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center'`

- [ ] **Step 3: Add the two new dependencies**

Append to `deploy/hf-spaces-dsi/requirements.txt`:

```
PyYAML>=6.0
jsonschema>=4.20.0
```

Then install them: `venv/bin/pip install "PyYAML>=6.0" "jsonschema>=4.20.0"`

- [ ] **Step 4: Create the package files**

```bash
mkdir -p dsi_command_center/core dsi_command_center/tests
touch dsi_command_center/__init__.py dsi_command_center/core/__init__.py dsi_command_center/tests/__init__.py
```

- [ ] **Step 5: Write `dsi_command_center/core/models.py`**

```python
"""Frozen dataclasses for every registry entity.

Geometries stay as raw GeoJSON dicts rather than shapely objects so these
models remain trivially serializable and the core modules stay import-light.
Callers that need geometry operations construct shapely shapes on demand.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List

COMMODITIES = ("coal", "cpo", "ferro_alloy")
ASSET_TYPES = ("mine", "plantation", "mill", "smelter", "port")
HAZARD_TYPES = ("flood", "landslide", "wildfire", "volcanic", "seismic")
SEGMENT_MODES = ("road", "rail", "barge", "sea")
BANDS = ("low", "medium", "high")


@dataclass(frozen=True)
class Asset:
    id: str
    name: str
    commodity: str
    asset_type: str
    lon: float
    lat: float
    throughput_tpd: float
    source: str
    geometry: Dict[str, Any]


@dataclass(frozen=True)
class Segment:
    mode: str
    throughput_tpd: float
    coordinates: List[List[float]]


@dataclass(frozen=True)
class Corridor:
    id: str
    name: str
    commodity: str
    asset_ids: List[str]
    segments: List[Segment]

    @property
    def throughput_tpd(self):
        """A corridor moves no more than its thinnest segment."""
        return min(seg.throughput_tpd for seg in self.segments)


@dataclass(frozen=True)
class HazardBand:
    hazard_type: str
    band: str
    geometry: Dict[str, Any]


@dataclass(frozen=True)
class Scenario:
    id: str
    name: str
    hazard_type: str
    band: str
    window: str
    geometry: Dict[str, Any]


@dataclass(frozen=True)
class Registry:
    assets: Dict[str, Asset]
    corridors: Dict[str, Corridor]
    hazards: List[HazardBand]
    scenarios: Dict[str, Scenario]
    economics: Dict[str, Any]
    hash: str = field(default="")
```

- [ ] **Step 6: Write `dsi_command_center/core/registry.py`**

```python
"""Load, validate, and hash the checked-in registry.

Validation is deliberately strict and fails loudly: a registry that names a
non-existent asset or a commodity with no price would otherwise produce a
plausible-looking wall full of silently wrong numbers.
"""
import hashlib
import json
import os

import yaml

from dsi_command_center.core.models import (
    ASSET_TYPES, BANDS, COMMODITIES, HAZARD_TYPES, SEGMENT_MODES,
    Asset, Corridor, HazardBand, Registry, Scenario, Segment,
)

ASSETS_FILE = "assets.geojson"
CORRIDORS_FILE = "corridors.geojson"
HAZARDS_FILE = "hazard_susceptibility.geojson"
SCENARIOS_DIR = "scenarios"
ECONOMICS_FILE = "economics.yaml"


class RegistryError(ValueError):
    """Raised when the registry on disk is missing, malformed, or inconsistent."""


def _require(condition, message):
    if not condition:
        raise RegistryError(message)


def _read_json(path):
    if not os.path.exists(path):
        raise RegistryError(f"registry file not found: {path}")
    with open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def _registry_files(registry_dir):
    """Every file whose bytes contribute to the registry hash, in stable order."""
    paths = [
        os.path.join(registry_dir, ASSETS_FILE),
        os.path.join(registry_dir, CORRIDORS_FILE),
        os.path.join(registry_dir, HAZARDS_FILE),
        os.path.join(registry_dir, ECONOMICS_FILE),
    ]
    scenarios_dir = os.path.join(registry_dir, SCENARIOS_DIR)
    if os.path.isdir(scenarios_dir):
        paths.extend(
            os.path.join(scenarios_dir, name)
            for name in sorted(os.listdir(scenarios_dir))
            if name.endswith(".json")
        )
    return paths


def _hash_registry(registry_dir):
    digest = hashlib.sha256()
    for path in _registry_files(registry_dir):
        if os.path.exists(path):
            with open(path, "rb") as fh:
                digest.update(fh.read())
    return digest.hexdigest()[:12]


def _load_assets(registry_dir):
    collection = _read_json(os.path.join(registry_dir, ASSETS_FILE))
    assets = {}
    for feature in collection.get("features", []):
        props = feature.get("properties", {})
        asset_id = props.get("id")
        _require(asset_id, "asset feature is missing an 'id' property")
        _require(asset_id not in assets, f"duplicate asset id {asset_id!r}")
        _require(
            props.get("commodity") in COMMODITIES,
            f"asset {asset_id!r} has commodity {props.get('commodity')!r}, "
            f"expected one of {COMMODITIES}",
        )
        _require(
            props.get("asset_type") in ASSET_TYPES,
            f"asset {asset_id!r} has asset_type {props.get('asset_type')!r}, "
            f"expected one of {ASSET_TYPES}",
        )
        _require(feature.get("geometry"), f"asset {asset_id!r} has no AOI geometry")
        assets[asset_id] = Asset(
            id=asset_id,
            name=props["name"],
            commodity=props["commodity"],
            asset_type=props["asset_type"],
            lon=float(props["lon"]),
            lat=float(props["lat"]),
            throughput_tpd=float(props["throughput_tpd"]),
            source=props.get("source", "unspecified"),
            geometry=feature["geometry"],
        )
    _require(assets, "registry contains no assets")
    return assets


def _load_corridors(registry_dir, assets):
    collection = _read_json(os.path.join(registry_dir, CORRIDORS_FILE))
    corridors = {}
    for feature in collection.get("features", []):
        props = feature.get("properties", {})
        corridor_id = props.get("id")
        _require(corridor_id, "corridor feature is missing an 'id' property")
        _require(corridor_id not in corridors, f"duplicate corridor id {corridor_id!r}")
        _require(
            props.get("commodity") in COMMODITIES,
            f"corridor {corridor_id!r} has commodity {props.get('commodity')!r}, "
            f"expected one of {COMMODITIES}",
        )

        asset_ids = props.get("asset_ids") or []
        _require(asset_ids, f"corridor {corridor_id!r} references no assets")
        for asset_id in asset_ids:
            _require(
                asset_id in assets,
                f"corridor {corridor_id!r} references unknown asset {asset_id!r}",
            )

        raw_segments = props.get("segments") or []
        _require(raw_segments, f"corridor {corridor_id!r} has no segments")
        segments = []
        for index, raw in enumerate(raw_segments):
            _require(
                raw.get("mode") in SEGMENT_MODES,
                f"corridor {corridor_id!r} segment {index} has mode {raw.get('mode')!r}, "
                f"expected one of {SEGMENT_MODES}",
            )
            _require(
                len(raw.get("coordinates") or []) >= 2,
                f"corridor {corridor_id!r} segment {index} needs at least two coordinates",
            )
            segments.append(Segment(
                mode=raw["mode"],
                throughput_tpd=float(raw["throughput_tpd"]),
                coordinates=raw["coordinates"],
            ))

        corridors[corridor_id] = Corridor(
            id=corridor_id,
            name=props["name"],
            commodity=props["commodity"],
            asset_ids=list(asset_ids),
            segments=segments,
        )
    _require(corridors, "registry contains no corridors")
    return corridors


def _load_hazards(registry_dir):
    collection = _read_json(os.path.join(registry_dir, HAZARDS_FILE))
    hazards = []
    for feature in collection.get("features", []):
        props = feature.get("properties", {})
        _require(
            props.get("hazard_type") in HAZARD_TYPES,
            f"hazard has hazard_type {props.get('hazard_type')!r}, "
            f"expected one of {HAZARD_TYPES}",
        )
        _require(
            props.get("band") in BANDS,
            f"hazard has band {props.get('band')!r}, expected one of {BANDS}",
        )
        _require(feature.get("geometry"), "hazard feature has no geometry")
        hazards.append(HazardBand(
            hazard_type=props["hazard_type"],
            band=props["band"],
            geometry=feature["geometry"],
        ))
    return hazards


def _load_scenarios(registry_dir):
    scenarios_dir = os.path.join(registry_dir, SCENARIOS_DIR)
    scenarios = {}
    if not os.path.isdir(scenarios_dir):
        return scenarios
    for name in sorted(os.listdir(scenarios_dir)):
        if not name.endswith(".json"):
            continue
        raw = _read_json(os.path.join(scenarios_dir, name))
        scenario_id = raw.get("id")
        _require(scenario_id, f"scenario {name} is missing an 'id'")
        _require(
            raw.get("hazard_type") in HAZARD_TYPES,
            f"scenario {scenario_id!r} has hazard_type {raw.get('hazard_type')!r}, "
            f"expected one of {HAZARD_TYPES}",
        )
        _require(
            raw.get("band") in BANDS,
            f"scenario {scenario_id!r} has band {raw.get('band')!r}, expected one of {BANDS}",
        )
        scenarios[scenario_id] = Scenario(
            id=scenario_id,
            name=raw["name"],
            hazard_type=raw["hazard_type"],
            band=raw["band"],
            window=raw.get("window", ""),
            geometry=raw["geometry"],
        )
    return scenarios


def _load_economics(registry_dir, assets, hazards, scenarios):
    path = os.path.join(registry_dir, ECONOMICS_FILE)
    if not os.path.exists(path):
        raise RegistryError(f"registry file not found: {path}")
    with open(path, "rb") as fh:
        economics = yaml.safe_load(fh.read().decode("utf-8")) or {}

    for key in ("price_usd_per_tonne", "disruption_days", "protection_uplift",
                "corridor_weights", "eo_gain", "uc2_weights", "uc3_weights",
                "change_disruption_days", "bottleneck_disruption_days"):
        _require(key in economics, f"economics.yaml is missing required key {key!r}")

    for key in ("change_disruption_days", "bottleneck_disruption_days"):
        for status in ("clear", "medium", "high"):
            _require(
                status in economics[key],
                f"economics.yaml {key} is missing status {status!r}",
            )

    prices = economics["price_usd_per_tonne"]
    for commodity in sorted({asset.commodity for asset in assets.values()}):
        _require(
            commodity in prices,
            f"economics.yaml has no price for commodity {commodity!r}, "
            "which is present in assets.geojson",
        )

    disruption = economics["disruption_days"]
    present_hazards = {hazard.hazard_type for hazard in hazards}
    present_hazards.update(scenario.hazard_type for scenario in scenarios.values())
    for hazard_type in sorted(present_hazards):
        _require(
            hazard_type in disruption,
            f"economics.yaml has no disruption_days for hazard {hazard_type!r}",
        )
        for band in BANDS:
            _require(
                band in disruption[hazard_type],
                f"economics.yaml disruption_days.{hazard_type} is missing band {band!r}",
            )
    return economics


def load_registry(registry_dir):
    """Load and fully validate the registry at `registry_dir`.

    Raises RegistryError with a message naming the offending file and entity
    if anything is missing, malformed, or internally inconsistent.
    """
    assets = _load_assets(registry_dir)
    corridors = _load_corridors(registry_dir, assets)
    hazards = _load_hazards(registry_dir)
    scenarios = _load_scenarios(registry_dir)
    economics = _load_economics(registry_dir, assets, hazards, scenarios)
    return Registry(
        assets=assets,
        corridors=corridors,
        hazards=hazards,
        scenarios=scenarios,
        economics=economics,
        hash=_hash_registry(registry_dir),
    )
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_registry.py -q`
Expected: PASS, 5 tests.

- [ ] **Step 8: Commit**

```bash
git add dsi_command_center deploy/hf-spaces-dsi/requirements.txt
git commit -m "feat(dsi-cc): registry data model, loader, and strict validation"
```

---

## Sprint 1 — Registry data

### Task 3: Generate the asset, corridor, and hazard layers

The registry the app reads is always the GeoJSON. A small authoring script generates it from compact tables so the twelve AOI polygons and six corridor geometries do not have to be hand-typed. Replacing the demo registry with real DSI data means replacing the GeoJSON files — the generator is a convenience, not a dependency.

**Files:**
- Create: `dsi_command_center/registry/build_registry.py`
- Create (generated, committed): `dsi_command_center/registry/assets.geojson`, `dsi_command_center/registry/corridors.geojson`, `dsi_command_center/registry/hazard_susceptibility.geojson`
- Test: `dsi_command_center/tests/test_registry_data.py`

**Interfaces:**
- Consumes: `core.registry.load_registry`, `core.models.COMMODITIES`.
- Produces: a registry directory at `dsi_command_center/registry/` containing 12 assets and 6 corridors. Asset ids: `kideco_paser`, `adaro_tabalong`, `berau_coal`, `bukit_asam`, `rokan_hulu`, `pelalawan`, `kotawaringin`, `imip_morowali`, `konawe_smelter`, `tarahan_terminal`, `taboneo_anchorage`, `dumai_terminal`. Corridor ids: `barito_barge`, `paser_haul_road`, `berau_river`, `tanjung_enim_rail`, `riau_cpo`, `sulawesi_ferro`.

- [ ] **Step 1: Write the failing test**

```python
# dsi_command_center/tests/test_registry_data.py
"""Guards on the checked-in demo registry itself, not on the loader."""
import os

from dsi_command_center.core.models import COMMODITIES
from dsi_command_center.core.registry import load_registry

REGISTRY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry")

EXPECTED_ASSETS = {
    "kideco_paser", "adaro_tabalong", "berau_coal", "bukit_asam",
    "rokan_hulu", "pelalawan", "kotawaringin",
    "imip_morowali", "konawe_smelter",
    "tarahan_terminal", "taboneo_anchorage", "dumai_terminal",
}
EXPECTED_CORRIDORS = {
    "barito_barge", "paser_haul_road", "berau_river",
    "tanjung_enim_rail", "riau_cpo", "sulawesi_ferro",
}


def test_registry_loads_and_has_expected_shape():
    registry = load_registry(REGISTRY_DIR)
    assert set(registry.assets) == EXPECTED_ASSETS
    assert set(registry.corridors) == EXPECTED_CORRIDORS


def test_all_three_commodities_are_represented():
    registry = load_registry(REGISTRY_DIR)
    present = {asset.commodity for asset in registry.assets.values()}
    assert present == set(COMMODITIES)


def test_every_commodity_has_at_least_one_corridor():
    registry = load_registry(REGISTRY_DIR)
    covered = {corridor.commodity for corridor in registry.corridors.values()}
    assert covered == set(COMMODITIES)


def test_three_ports_exist_and_span_coal_and_cpo():
    registry = load_registry(REGISTRY_DIR)
    ports = [a for a in registry.assets.values() if a.asset_type == "port"]
    assert len(ports) == 3
    assert {p.commodity for p in ports} == {"coal", "cpo"}


def test_all_assets_sit_inside_indonesia_bbox():
    registry = load_registry(REGISTRY_DIR)
    for asset in registry.assets.values():
        assert 95.0 <= asset.lon <= 141.0, f"{asset.id} lon out of range"
        assert -11.0 <= asset.lat <= 6.0, f"{asset.id} lat out of range"


def test_every_asset_aoi_is_a_closed_polygon_around_its_centroid():
    registry = load_registry(REGISTRY_DIR)
    for asset in registry.assets.values():
        ring = asset.geometry["coordinates"][0]
        assert asset.geometry["type"] == "Polygon"
        assert ring[0] == ring[-1], f"{asset.id} AOI ring is not closed"
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        assert min(lons) < asset.lon < max(lons), f"{asset.id} centroid outside AOI"
        assert min(lats) < asset.lat < max(lats), f"{asset.id} centroid outside AOI"


def test_hazard_layer_covers_all_five_types():
    registry = load_registry(REGISTRY_DIR)
    assert {h.hazard_type for h in registry.hazards} == {
        "flood", "landslide", "wildfire", "volcanic", "seismic"}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_registry_data.py -q`
Expected: FAIL with `RegistryError: registry file not found: .../registry/assets.geojson`

- [ ] **Step 3: Write the authoring script**

```python
# dsi_command_center/registry/build_registry.py
"""Generate the demo registry GeoJSON from compact tables.

Run with:
    venv/bin/python -m dsi_command_center.registry.build_registry

Coordinates are public, approximate reference points for well-known
Indonesian coal, palm-oil, and nickel/ferro-alloy operations and their export
terminals. They stand in for DSI's asset master and are accurate to roughly a
few kilometres. See PROVENANCE.md.
"""
import json
import os

AOI_HALF_DEG = 0.011  # ~2.4 km box, matched to a 224 px Sentinel-2 tile at 10 m

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# id, name, commodity, asset_type, lon, lat, throughput_tpd
ASSETS = [
    ("kideco_paser", "Kideco - Paser", "coal", "mine", 116.1500, -1.6333, 90000),
    ("adaro_tabalong", "Adaro - Tabalong", "coal", "mine", 115.4667, -2.1833, 160000),
    ("berau_coal", "Berau Coal - Berau", "coal", "mine", 117.3500, 2.0500, 70000),
    ("bukit_asam", "Bukit Asam - Muara Enim", "coal", "mine", 103.7800, -3.7500, 80000),
    ("rokan_hulu", "Rokan Hulu Estate", "cpo", "plantation", 100.7833, 0.9833, 2400),
    ("pelalawan", "Pelalawan Estate and Mill", "cpo", "mill", 102.0000, -0.1500, 3100),
    ("kotawaringin", "Kotawaringin Estate", "cpo", "plantation", 111.6667, -2.6500, 2800),
    ("imip_morowali", "IMIP Morowali", "ferro_alloy", "smelter", 121.9500, -2.6200, 11000),
    ("konawe_smelter", "Konawe Smelter", "ferro_alloy", "smelter", 122.1500, -3.9500, 6000),
    ("tarahan_terminal", "Tarahan Coal Terminal", "coal", "port", 105.3167, -5.5333, 70000),
    ("taboneo_anchorage", "Taboneo Anchorage", "coal", "port", 114.4500, -3.7000, 150000),
    ("dumai_terminal", "Dumai Terminal", "cpo", "port", 101.4500, 1.6800, 5200),
]

# id, name, commodity, [asset_ids], [(mode, throughput_tpd, [(lon, lat), ...]), ...]
CORRIDORS = [
    ("barito_barge", "Barito Barge Corridor", "coal",
     ["adaro_tabalong", "taboneo_anchorage"],
     [("road", 160000, [(115.4667, -2.1833), (115.3800, -2.3500)]),
      ("barge", 150000, [(115.3800, -2.3500), (114.7500, -3.2000), (114.4500, -3.7000)])]),

    ("paser_haul_road", "Paser Haul Road Corridor", "coal",
     ["kideco_paser"],
     [("road", 90000, [(116.1500, -1.6333), (116.3500, -1.7500)]),
      ("sea", 90000, [(116.3500, -1.7500), (116.6000, -1.8500)])]),

    ("berau_river", "Berau River Corridor", "coal",
     ["berau_coal"],
     [("road", 70000, [(117.3500, 2.0500), (117.5000, 2.1000)]),
      ("barge", 70000, [(117.5000, 2.1000), (117.8500, 2.2500)])]),

    ("tanjung_enim_rail", "Tanjung Enim Rail Corridor", "coal",
     ["bukit_asam", "tarahan_terminal"],
     [("rail", 80000, [(103.7800, -3.7500), (104.5000, -4.5000), (105.3167, -5.5333)])]),

    ("riau_cpo", "Riau CPO Corridor", "cpo",
     ["rokan_hulu", "pelalawan", "dumai_terminal"],
     [("road", 2400, [(100.7833, 0.9833), (101.1000, 1.2000)]),
      ("road", 3100, [(102.0000, -0.1500), (101.6000, 0.7000), (101.1000, 1.2000)]),
      ("road", 5200, [(101.1000, 1.2000), (101.4500, 1.6800)])]),

    ("sulawesi_ferro", "Sulawesi Ferro Alloy Corridor", "ferro_alloy",
     ["imip_morowali", "konawe_smelter"],
     [("road", 6000, [(122.1500, -3.9500), (121.9500, -2.6200)]),
      ("sea", 11000, [(121.9500, -2.6200), (122.4000, -2.2000)])]),
]

# hazard_type, band, (min_lon, min_lat, max_lon, max_lat)
HAZARDS = [
    ("flood", "high", (114.20, -3.90, 115.60, -2.00)),      # Barito basin
    ("flood", "medium", (103.50, -5.80, 105.60, -3.50)),    # South Sumatra lowlands
    ("flood", "high", (101.00, 1.30, 101.80, 1.95)),        # Dumai coastal plain
    ("landslide", "high", (116.00, -1.90, 116.70, -1.45)),  # Paser uplands
    ("landslide", "medium", (117.20, 1.90, 117.95, 2.35)),  # Berau uplands
    ("wildfire", "high", (100.50, -0.40, 102.30, 1.20)),    # Riau peat
    ("wildfire", "medium", (111.40, -2.90, 112.00, -2.35)), # Central Kalimantan peat
    ("volcanic", "medium", (105.10, -5.80, 105.60, -5.30)), # Sunda Strait
    ("seismic", "high", (121.60, -4.20, 122.60, -2.10)),    # Sulawesi fault zone
    ("seismic", "medium", (100.40, -0.60, 102.40, 1.30)),   # Sumatra fault
]


def _box(lon, lat, half=AOI_HALF_DEG):
    """Closed square ring centred on (lon, lat)."""
    return [[
        [round(lon - half, 6), round(lat - half, 6)],
        [round(lon + half, 6), round(lat - half, 6)],
        [round(lon + half, 6), round(lat + half, 6)],
        [round(lon - half, 6), round(lat + half, 6)],
        [round(lon - half, 6), round(lat - half, 6)],
    ]]


def _bbox_ring(min_lon, min_lat, max_lon, max_lat):
    return [[
        [min_lon, min_lat], [max_lon, min_lat],
        [max_lon, max_lat], [min_lon, max_lat], [min_lon, min_lat],
    ]]


def build_assets():
    features = []
    for asset_id, name, commodity, asset_type, lon, lat, tpd in ASSETS:
        features.append({
            "type": "Feature",
            "properties": {
                "id": asset_id, "name": name, "commodity": commodity,
                "asset_type": asset_type, "lon": lon, "lat": lat,
                "throughput_tpd": float(tpd),
                "source": "public reference point, approximate to a few km",
            },
            "geometry": {"type": "Polygon", "coordinates": _box(lon, lat)},
        })
    return {"type": "FeatureCollection", "features": features}


def build_corridors():
    features = []
    for corridor_id, name, commodity, asset_ids, segments in CORRIDORS:
        features.append({
            "type": "Feature",
            "properties": {
                "id": corridor_id, "name": name, "commodity": commodity,
                "asset_ids": asset_ids,
                "segments": [
                    {"mode": mode, "throughput_tpd": float(tpd),
                     "coordinates": [[lon, lat] for lon, lat in coords]}
                    for mode, tpd, coords in segments
                ],
            },
            "geometry": {
                "type": "MultiLineString",
                "coordinates": [[[lon, lat] for lon, lat in coords]
                                for _, _, coords in segments],
            },
        })
    return {"type": "FeatureCollection", "features": features}


def build_hazards():
    features = []
    for hazard_type, band, bbox in HAZARDS:
        features.append({
            "type": "Feature",
            "properties": {"hazard_type": hazard_type, "band": band},
            "geometry": {"type": "Polygon", "coordinates": _bbox_ring(*bbox)},
        })
    return {"type": "FeatureCollection", "features": features}


def _write(name, payload):
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")
    print(f"wrote {path}")


def main():
    _write("assets.geojson", build_assets())
    _write("corridors.geojson", build_corridors())
    _write("hazard_susceptibility.geojson", build_hazards())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Create the package init and run the generator**

```bash
touch dsi_command_center/registry/__init__.py
venv/bin/python -m dsi_command_center.registry.build_registry
```

Expected: three `wrote .../registry/*.geojson` lines.

- [ ] **Step 5: Run the tests — they will still fail on the missing economics and scenarios**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_registry_data.py -q`
Expected: FAIL with `RegistryError: registry file not found: .../registry/economics.yaml`. That is the correct failure; Task 4 supplies it.

- [ ] **Step 6: Commit**

```bash
git add dsi_command_center/registry dsi_command_center/tests/test_registry_data.py
git commit -m "feat(dsi-cc): asset, corridor, and hazard registry layers"
```

---

### Task 4: Economics assumptions, scenarios, and provenance

**Files:**
- Create: `dsi_command_center/registry/economics.yaml`
- Create: `dsi_command_center/registry/scenarios/barito_flood.json`, `sulawesi_seismic.json`, `riau_haze.json`
- Create: `dsi_command_center/registry/PROVENANCE.md`
- Test: `dsi_command_center/tests/test_registry_data.py` (extend)

**Interfaces:**
- Consumes: `core.registry.load_registry`.
- Produces: `registry.economics` dict with keys `price_usd_per_tonne`, `disruption_days`, `protection_uplift`, `corridor_weights`, `eo_gain`, `uc2_weights`, `uc3_weights`, `stale_after_hours`. Scenario ids: `barito_flood`, `sulawesi_seismic`, `riau_haze`.

- [ ] **Step 1: Write the failing test — append to `dsi_command_center/tests/test_registry_data.py`**

```python
EXPECTED_SCENARIOS = {"barito_flood", "sulawesi_seismic", "riau_haze"}


def test_scenarios_are_present():
    registry = load_registry(REGISTRY_DIR)
    assert set(registry.scenarios) == EXPECTED_SCENARIOS


def test_every_economics_range_is_ordered_low_to_high():
    """A [hi, lo] range would silently invert every value-at-risk figure."""
    registry = load_registry(REGISTRY_DIR)
    econ = registry.economics

    for commodity, bounds in econ["price_usd_per_tonne"].items():
        assert bounds[0] <= bounds[1], f"price range for {commodity} is inverted"
        assert bounds[0] > 0, f"price range for {commodity} must be positive"

    for hazard_type, bands in econ["disruption_days"].items():
        for band, bounds in bands.items():
            assert bounds[0] <= bounds[1], f"disruption_days.{hazard_type}.{band} is inverted"
            assert bounds[0] >= 0

    for key in ("change_disruption_days", "bottleneck_disruption_days"):
        for status, bounds in econ[key].items():
            assert bounds[0] <= bounds[1], f"{key}.{status} is inverted"
            assert bounds[0] >= 0

    assert econ["protection_uplift"][0] <= econ["protection_uplift"][1]
    assert 0 < econ["protection_uplift"][0] < 1
    assert 0 < econ["protection_uplift"][1] <= 1


def test_status_keyed_disruption_tables_increase_with_severity():
    registry = load_registry(REGISTRY_DIR)
    for key in ("change_disruption_days", "bottleneck_disruption_days"):
        table = registry.economics[key]
        assert table["clear"][1] <= table["medium"][1] <= table["high"][1], (
            f"{key} is not monotonic across statuses")


def test_disruption_days_increase_with_band_severity():
    registry = load_registry(REGISTRY_DIR)
    for hazard_type, bands in registry.economics["disruption_days"].items():
        assert bands["low"][1] <= bands["medium"][1] <= bands["high"][1], (
            f"disruption_days.{hazard_type} is not monotonic across bands")


def test_weight_sets_sum_to_one():
    registry = load_registry(REGISTRY_DIR)
    econ = registry.economics
    for key in ("corridor_weights", "uc2_weights", "uc3_weights"):
        total = sum(econ[key].values())
        assert abs(total - 1.0) < 1e-9, f"{key} sums to {total}, expected 1.0"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_registry_data.py -q`
Expected: FAIL with `RegistryError: registry file not found: .../registry/economics.yaml`

- [ ] **Step 3: Write `dsi_command_center/registry/economics.yaml`**

Every number here is an assumption, and every assumption is rendered verbatim on the wall behind the `A` key. Comments naming the basis are part of the deliverable, not decoration.

```yaml
# Value-at-risk assumptions for the DSI Geospatial Risk Command Center.
#
# Every entry is a [low, high] range, so every figure the wall shows is a
# range. Nothing here is audited. This file is displayed verbatim in the
# wall's Assumptions panel, so treat the comments as user-facing copy.

# Indicative export prices per tonne, USD. Wide ranges deliberately span
# recent multi-year swings rather than pinning a spot price.
price_usd_per_tonne:
  coal: [85, 130]           # thermal coal, indicative FOB Indonesia range
  cpo: [700, 1100]          # crude palm oil, indicative FOB range
  ferro_alloy: [1200, 1800] # ferronickel, indicative contained-metal basis

# Days of throughput lost when a corridor is exposed, by hazard and band.
# Derived from typical disruption durations, not from DSI incident records.
disruption_days:
  flood:
    low: [0.5, 1]
    medium: [1, 3]
    high: [3, 7]
  landslide:
    low: [0.5, 1]
    medium: [2, 5]
    high: [5, 14]
  wildfire:
    low: [0.5, 1]
    medium: [1, 4]
    high: [4, 10]
  volcanic:
    low: [0.5, 2]
    medium: [2, 6]
    high: [6, 21]
  seismic:
    low: [1, 2]
    medium: [3, 10]
    high: [10, 30]

# THE MOST CONTESTABLE NUMBER IN THIS SYSTEM.
# The share of exposed value that earlier warning actually preserves --
# through pre-positioning, rerouting, and contingency action. This is an
# assumption, not a measurement, and the range is wide because of that.
protection_uplift: [0.15, 0.30]

# A corridor is only as good as its worst link, so peak segment exposure
# dominates, with mean exposure carrying general degradation.
corridor_weights:
  max_segment: 0.7
  mean_segment: 0.3

# How strongly an observed Earth-observation signal (standing water, fresh
# disturbance near a segment) escalates that segment's static susceptibility.
# This is what makes use case 1 satellite-driven rather than a GIS overlay.
eo_gain: 0.4

# Weights for the use case 2 review-priority composite.
uc2_weights:
  growth: 0.4      # new disturbed footprint
  pressure: 0.2    # spatial concentration of disturbance
  excursion: 0.3   # change falling outside the licensed AOI
  stress: 0.1      # vegetation stress and flood scarring

# Weights for the use case 3 bottleneck composite.
uc3_weights:
  yard_change: 0.3    # stockpile/yard footprint change, an AREA PROXY
  coastal_flood: 0.4  # observed water and coastal susceptibility
  access: 0.3         # exposure of approach corridor segments

# Use case 2: days of operational disruption implied by leaving an
# environmental or operational change finding unmanaged, by review-priority
# status. Keyed by status, not hazard band, because the driver is a change
# finding rather than a hazard.
change_disruption_days:
  clear: [0, 0.5]
  medium: [0.5, 2]
  high: [2, 6]

# Use case 3: days to clear an export bottleneck, by bottleneck status.
bottleneck_disruption_days:
  clear: [0, 1]
  medium: [1, 4]
  high: [4, 12]

# The wall shows a DATA STALE chip once the build is older than this.
stale_after_hours: 36
```

- [ ] **Step 4: Write the three scenario files**

```json
// dsi_command_center/registry/scenarios/barito_flood.json
{
  "id": "barito_flood",
  "name": "Barito Basin Flood",
  "hazard_type": "flood",
  "band": "high",
  "window": "2026-02-01/2026-02-28",
  "geometry": {
    "type": "Polygon",
    "coordinates": [[
      [114.10, -3.95], [115.70, -3.95], [115.70, -1.95],
      [114.10, -1.95], [114.10, -3.95]
    ]]
  }
}
```

```json
// dsi_command_center/registry/scenarios/sulawesi_seismic.json
{
  "id": "sulawesi_seismic",
  "name": "Central Sulawesi Seismic Event",
  "hazard_type": "seismic",
  "band": "high",
  "window": "2026-04-11/2026-04-25",
  "geometry": {
    "type": "Polygon",
    "coordinates": [[
      [121.50, -4.30], [122.70, -4.30], [122.70, -2.00],
      [121.50, -2.00], [121.50, -4.30]
    ]]
  }
}
```

```json
// dsi_command_center/registry/scenarios/riau_haze.json
{
  "id": "riau_haze",
  "name": "Riau Peat Fire and Haze",
  "hazard_type": "wildfire",
  "band": "high",
  "window": "2026-08-01/2026-09-15",
  "geometry": {
    "type": "Polygon",
    "coordinates": [[
      [100.30, -0.60], [102.40, -0.60], [102.40, 1.95],
      [100.30, 1.95], [100.30, -0.60]
    ]]
  }
}
```

Strip the `//` comment lines when writing the files — JSON does not permit comments. They are there to name the target path only.

- [ ] **Step 5: Write `dsi_command_center/registry/PROVENANCE.md`**

```markdown
# Registry provenance

Every layer in this directory is curated from public sources for demonstration.
None of it is DSI-internal data. Replace these files with DSI's own asset
master, corridor definitions, and hazard models before drawing operational
conclusions from anything the wall displays.

## assets.geojson

Twelve monitored sites: four coal mines, three CPO estates/mills, two ferro
alloy smelter complexes, and three export terminals.

- **Source:** public reference points for well-known Indonesian operations.
- **Accuracy:** centroids are approximate to roughly a few kilometres.
- **AOI polygons:** synthetic 2.4 km squares centred on each point, sized to
  one 224 px Sentinel-2 tile at 10 m. They are NOT licensed concession
  boundaries. Any "change outside the AOI" figure is therefore a demo
  artifact of the box size, not a compliance finding.
- **`throughput_tpd`:** order-of-magnitude estimates from public capacity
  reporting, not contracted volumes.

## corridors.geojson

Six corridors linking those assets to tidewater. Segment geometries are
simplified straight-line approximations of the real road, rail, barge, and sea
routes — they capture which assets depend on which route, not the true
alignment. Three corridors terminate at a registered port asset (Taboneo,
Tarahan, Dumai); three terminate at coastal loading points that are segment
endpoints only.

## hazard_susceptibility.geojson

Coarse rectangular susceptibility bands for flood, landslide, wildfire,
volcanic, and seismic hazard, placed over regions with publicly documented
exposure. These are **not** engineering-grade hazard models. They are shaped to
be plausible and to exercise the exposure logic.

## scenarios/

Three authored events. They are illustrative constructions used to show the
wall reacting to a change — not records of real events, and not a live feed.

## economics.yaml

Indicative price, disruption, and uplift assumptions with the basis for each
named inline. `protection_uplift` is the least defensible figure in the system
and is stated as a wide range for that reason. The whole file is rendered
verbatim in the wall's Assumptions panel.
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests -q`
Expected: PASS, 18 tests (5 from Task 2, 7 from Task 3, 6 added here).

- [ ] **Step 7: Commit**

```bash
git add dsi_command_center/registry dsi_command_center/tests
git commit -m "feat(dsi-cc): economics assumptions, scenario events, and provenance"
```

---

## Sprint 2 — Core models

### Task 5: Status mapping and corridor exposure

**Files:**
- Create: `dsi_command_center/core/status.py`
- Create: `dsi_command_center/core/corridor_graph.py`
- Test: `dsi_command_center/tests/test_status.py`, `dsi_command_center/tests/test_corridor_graph.py`

**Interfaces:**
- Consumes: `core.models.Asset`, `Corridor`, `Segment`, `HazardBand`, `Scenario`; `shapely.geometry.shape`, `LineString`.
- Produces:
  - `core.status.status_for(score: float) -> str` returning `"high" | "medium" | "clear"`; `core.status.status_text(status: str) -> str` returning `"High exposure" | "Elevated" | "Clear"`; constants `HIGH_THRESHOLD = 65.0`, `MEDIUM_THRESHOLD = 40.0`.
  - `core.corridor_graph.BAND_SCORE` dict mapping `low/medium/high` to `25.0/55.0/85.0`.
  - `core.corridor_graph.active_hazards(hazards, scenarios, active_scenario_ids) -> list[HazardBand]`
  - `core.corridor_graph.asset_exposure(asset, hazards) -> dict` with keys `score`, `hazard_types`, `band`
  - `core.corridor_graph.segment_exposure(segment, hazards) -> dict` with keys `score`, `hazard_types`
  - `core.corridor_graph.apply_eo_modulation(base_score, eo_signal, eo_gain) -> float`
  - `core.corridor_graph.corridor_exposure(corridor, hazards, eo_signals, weights, eo_gain) -> dict` with keys `corridor_id`, `score`, `status`, `max_segment`, `mean_segment`, `hazard_types`, `worst_segment_index`

- [ ] **Step 1: Write the failing status test**

```python
# dsi_command_center/tests/test_status.py
import pytest

from dsi_command_center.core.status import (
    HIGH_THRESHOLD, MEDIUM_THRESHOLD, status_for, status_text,
)


@pytest.mark.parametrize("score,expected", [
    (0.0, "clear"), (39.9, "clear"),
    (40.0, "medium"), (64.9, "medium"),
    (65.0, "high"), (100.0, "high"),
])
def test_status_for_boundaries(score, expected):
    assert status_for(score) == expected


def test_thresholds_are_exposed_for_reuse():
    assert MEDIUM_THRESHOLD == 40.0
    assert HIGH_THRESHOLD == 65.0


def test_status_text_never_returns_a_bare_colour_word():
    assert status_text("high") == "High exposure"
    assert status_text("medium") == "Elevated"
    assert status_text("clear") == "Clear"


def test_status_text_rejects_unknown_status():
    with pytest.raises(KeyError):
        status_text("critical")
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_status.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.core.status'`

- [ ] **Step 3: Write `dsi_command_center/core/status.py`**

```python
"""The single source of truth for turning a 0-100 score into a status.

Three levels only. Every consumer renders both the status and its text label,
because the wall must stay readable for colour-blind viewers and in
photographs of the screen.
"""

HIGH_THRESHOLD = 65.0
MEDIUM_THRESHOLD = 40.0

STATUS_TEXT = {
    "high": "High exposure",
    "medium": "Elevated",
    "clear": "Clear",
}


def status_for(score):
    """Map a 0-100 score onto 'high', 'medium', or 'clear'."""
    if score >= HIGH_THRESHOLD:
        return "high"
    if score >= MEDIUM_THRESHOLD:
        return "medium"
    return "clear"


def status_text(status):
    """The human-readable label that must accompany every status indicator."""
    return STATUS_TEXT[status]
```

- [ ] **Step 4: Run it to verify it passes**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_status.py -q`
Expected: PASS, 9 tests.

- [ ] **Step 5: Write the failing corridor-graph test**

```python
# dsi_command_center/tests/test_corridor_graph.py
import pytest

from dsi_command_center.core.corridor_graph import (
    BAND_SCORE, active_hazards, apply_eo_modulation, asset_exposure,
    corridor_exposure, segment_exposure,
)
from dsi_command_center.core.models import (
    Asset, Corridor, HazardBand, Scenario, Segment,
)

WEIGHTS = {"max_segment": 0.7, "mean_segment": 0.3}


def _box(min_lon, min_lat, max_lon, max_lat):
    return {"type": "Polygon", "coordinates": [[
        [min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat],
        [min_lon, max_lat], [min_lon, min_lat]]]}


def _asset(asset_id="mine_a", lon=100.0, lat=0.0, half=0.01):
    return Asset(
        id=asset_id, name=asset_id, commodity="coal", asset_type="mine",
        lon=lon, lat=lat, throughput_tpd=1000.0, source="test",
        geometry=_box(lon - half, lat - half, lon + half, lat + half))


def _hazard(hazard_type="flood", band="high", bbox=(99.5, -0.5, 100.5, 0.5)):
    return HazardBand(hazard_type=hazard_type, band=band, geometry=_box(*bbox))


def _corridor(segments):
    return Corridor(id="c1", name="C1", commodity="coal",
                    asset_ids=["mine_a"], segments=segments)


def test_asset_outside_every_hazard_scores_zero():
    result = asset_exposure(_asset(lon=130.0, lat=-8.0), [_hazard()])
    assert result["score"] == 0.0
    assert result["hazard_types"] == []


def test_asset_inside_a_high_band_scores_the_high_band_value():
    result = asset_exposure(_asset(), [_hazard(band="high")])
    assert result["score"] == BAND_SCORE["high"]
    assert result["band"] == "high"
    assert result["hazard_types"] == ["flood"]


def test_overlapping_bands_take_the_worst_not_the_sum():
    """Two hazards must never push a score above the worst single band."""
    hazards = [_hazard(band="low"), _hazard(hazard_type="landslide", band="high")]
    result = asset_exposure(_asset(), hazards)
    assert result["score"] == BAND_SCORE["high"]
    assert sorted(result["hazard_types"]) == ["flood", "landslide"]


def test_segment_crossing_a_hazard_is_exposed_even_when_endpoints_are_outside():
    """A barge route that merely transits a flood zone is still disrupted."""
    segment = Segment(mode="barge", throughput_tpd=1000.0,
                      coordinates=[[98.0, 0.0], [102.0, 0.0]])
    result = segment_exposure(segment, [_hazard(band="high")])
    assert result["score"] == BAND_SCORE["high"]


def test_segment_clear_of_all_hazards_scores_zero():
    segment = Segment(mode="rail", throughput_tpd=1000.0,
                      coordinates=[[130.0, -8.0], [131.0, -8.0]])
    assert segment_exposure(segment, [_hazard()])["score"] == 0.0


def test_eo_modulation_raises_the_score_and_clamps_at_100():
    assert apply_eo_modulation(50.0, 0.0, 0.4) == 50.0
    assert apply_eo_modulation(50.0, 100.0, 0.4) == 90.0
    assert apply_eo_modulation(90.0, 100.0, 0.4) == 100.0


def test_eo_modulation_never_lowers_a_static_score():
    """Absence of an observed signal is not evidence of safety."""
    assert apply_eo_modulation(70.0, 0.0, 0.4) == 70.0


def test_corridor_score_is_dominated_by_its_worst_segment():
    exposed = Segment(mode="barge", throughput_tpd=1000.0,
                      coordinates=[[99.9, 0.0], [100.1, 0.0]])
    clear = Segment(mode="rail", throughput_tpd=1000.0,
                    coordinates=[[130.0, -8.0], [131.0, -8.0]])
    result = corridor_exposure(_corridor([exposed, clear]), [_hazard(band="high")],
                               eo_signals={}, weights=WEIGHTS, eo_gain=0.4)

    expected = 0.7 * 85.0 + 0.3 * (85.0 / 2)
    assert result["score"] == pytest.approx(expected)
    assert result["max_segment"] == 85.0
    assert result["worst_segment_index"] == 0
    assert result["status"] == "high"


def test_corridor_with_no_hazards_is_clear():
    clear = Segment(mode="rail", throughput_tpd=1000.0,
                    coordinates=[[130.0, -8.0], [131.0, -8.0]])
    result = corridor_exposure(_corridor([clear]), [], eo_signals={},
                               weights=WEIGHTS, eo_gain=0.4)
    assert result["score"] == 0.0
    assert result["status"] == "clear"


def test_eo_signal_escalates_a_medium_corridor_into_high():
    segment = Segment(mode="barge", throughput_tpd=1000.0,
                      coordinates=[[99.9, 0.0], [100.1, 0.0]])
    corridor = _corridor([segment])
    hazards = [_hazard(band="medium")]

    without = corridor_exposure(corridor, hazards, {}, WEIGHTS, 0.4)
    with_signal = corridor_exposure(corridor, hazards, {"c1": 100.0}, WEIGHTS, 0.4)

    assert without["status"] == "medium"
    assert with_signal["score"] > without["score"]
    assert with_signal["status"] == "high"


def test_active_hazards_returns_baseline_when_no_scenario_is_active():
    baseline = [_hazard()]
    scenarios = {"s1": Scenario(id="s1", name="S1", hazard_type="flood", band="high",
                                window="", geometry=_box(0, 0, 1, 1))}
    assert active_hazards(baseline, scenarios, []) == baseline


def test_active_scenario_is_appended_as_an_extra_hazard_band():
    baseline = [_hazard(band="low")]
    scenarios = {"s1": Scenario(id="s1", name="S1", hazard_type="flood", band="high",
                                window="", geometry=_box(99.0, -1.0, 101.0, 1.0))}
    result = active_hazards(baseline, scenarios, ["s1"])

    assert len(result) == 2
    assert asset_exposure(_asset(), result)["score"] == BAND_SCORE["high"]


def test_unknown_scenario_id_is_ignored_rather_than_crashing_the_wall():
    baseline = [_hazard()]
    assert active_hazards(baseline, {}, ["does_not_exist"]) == baseline
```

- [ ] **Step 6: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_corridor_graph.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.core.corridor_graph'`

- [ ] **Step 7: Write `dsi_command_center/core/corridor_graph.py`**

```python
"""Hazard intersection and corridor exposure propagation.

Two rules govern everything here:

1. Overlapping hazards take the WORST band, never a sum. A site in both a
   low flood band and a high landslide band is at high exposure, not at 110.
2. Earth-observation signals only ever RAISE exposure. Absence of an observed
   signal is not evidence of safety -- the satellite may simply not have seen
   it -- so `apply_eo_modulation` never lowers a static susceptibility score.
"""
from shapely.geometry import LineString, shape

from dsi_command_center.core.models import HazardBand
from dsi_command_center.core.status import status_for

BAND_SCORE = {"low": 25.0, "medium": 55.0, "high": 85.0}


def active_hazards(hazards, scenarios, active_scenario_ids):
    """Baseline susceptibility plus any activated scenario events.

    A scenario is an additional hazard band layered on top of the baseline;
    it never removes or replaces baseline bands. Unknown ids are ignored so a
    stale URL parameter cannot take the wall down.
    """
    if not active_scenario_ids:
        return hazards

    combined = list(hazards)
    for scenario_id in active_scenario_ids:
        scenario = scenarios.get(scenario_id)
        if scenario is None:
            continue
        combined.append(HazardBand(
            hazard_type=scenario.hazard_type,
            band=scenario.band,
            geometry=scenario.geometry,
        ))
    return combined


def _intersecting(geometry, hazards):
    """Every hazard band whose polygon intersects `geometry`."""
    hit = []
    for hazard in hazards:
        if geometry.intersects(shape(hazard.geometry)):
            hit.append(hazard)
    return hit


def _worst(hazards):
    """Score, band, and hazard types for a set of intersecting bands."""
    if not hazards:
        return 0.0, None, []
    worst = max(hazards, key=lambda h: BAND_SCORE[h.band])
    return (
        BAND_SCORE[worst.band],
        worst.band,
        sorted({h.hazard_type for h in hazards}),
    )


def asset_exposure(asset, hazards):
    """Static hazard exposure of one asset's AOI."""
    score, band, hazard_types = _worst(_intersecting(shape(asset.geometry), hazards))
    return {"score": score, "band": band, "hazard_types": hazard_types}


def segment_exposure(segment, hazards):
    """Static hazard exposure of one corridor segment.

    Uses the full LineString, not its endpoints -- a barge route that merely
    transits a flood zone is disrupted just as surely as one that starts in it.
    """
    line = LineString([(lon, lat) for lon, lat in segment.coordinates])
    score, _, hazard_types = _worst(_intersecting(line, hazards))
    return {"score": score, "hazard_types": hazard_types}


def apply_eo_modulation(base_score, eo_signal, eo_gain):
    """Escalate a static score by an observed 0-100 Earth-observation signal.

    Monotonic and clamped: the result is never below `base_score` and never
    above 100.
    """
    return float(min(100.0, base_score + eo_gain * max(0.0, eo_signal)))


def corridor_exposure(corridor, hazards, eo_signals, weights, eo_gain):
    """Fuse per-segment exposure into one corridor score.

    A corridor is only as good as its worst link, so peak segment exposure
    carries most of the weight, with mean exposure representing general
    degradation across the route.
    """
    per_segment = [segment_exposure(segment, hazards) for segment in corridor.segments]
    scores = [entry["score"] for entry in per_segment]

    max_segment = max(scores)
    mean_segment = sum(scores) / len(scores)
    base = weights["max_segment"] * max_segment + weights["mean_segment"] * mean_segment

    score = apply_eo_modulation(base, eo_signals.get(corridor.id, 0.0), eo_gain)

    hazard_types = sorted({
        hazard_type for entry in per_segment for hazard_type in entry["hazard_types"]
    })

    return {
        "corridor_id": corridor.id,
        "score": round(score, 1),
        "status": status_for(score),
        "max_segment": max_segment,
        "mean_segment": round(mean_segment, 1),
        "hazard_types": hazard_types,
        "worst_segment_index": scores.index(max_segment),
    }
```

- [ ] **Step 8: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_corridor_graph.py -q`
Expected: PASS, 13 tests.

- [ ] **Step 9: Commit**

```bash
git add dsi_command_center/core/status.py dsi_command_center/core/corridor_graph.py dsi_command_center/tests
git commit -m "feat(dsi-cc): status mapping and corridor hazard exposure propagation"
```

---

### Task 6: Parametric value at risk

**Files:**
- Create: `dsi_command_center/core/value_at_risk.py`
- Test: `dsi_command_center/tests/test_value_at_risk.py`

**Interfaces:**
- Consumes: nothing beyond stdlib.
- Produces:
  - `core.value_at_risk.exposure_fraction(score: float) -> float`
  - `core.value_at_risk.disruption_days_range(economics, hazard_types, band) -> tuple[float, float]`
  - `core.value_at_risk.corridor_var(throughput_tpd, commodity, exposure_score, days_range, economics) -> tuple[float, float]`
  - `core.value_at_risk.aggregate(ranges) -> tuple[float, float]`
  - `core.value_at_risk.format_usd(value: float) -> str` producing e.g. `"USD 1.1B"`, `"USD 210M"`
  - `core.value_at_risk.format_range(range_tuple) -> str` producing e.g. `"USD 0.8-1.5B"`
  - `core.value_at_risk.DISCLAIMER` = `"Illustrative scenario · not audited actual savings."`

- [ ] **Step 1: Write the failing test**

```python
# dsi_command_center/tests/test_value_at_risk.py
import pytest

from dsi_command_center.core.value_at_risk import (
    DISCLAIMER, aggregate, corridor_var, disruption_days_range,
    exposure_fraction, format_range, format_usd,
)

ECONOMICS = {
    "price_usd_per_tonne": {"coal": [85, 130], "cpo": [700, 1100],
                            "ferro_alloy": [1200, 1800]},
    "disruption_days": {
        "flood": {"low": [0.5, 1], "medium": [1, 3], "high": [3, 7]},
        "seismic": {"low": [1, 2], "medium": [3, 10], "high": [10, 30]},
    },
    "protection_uplift": [0.15, 0.30],
}


def test_exposure_fraction_is_the_score_as_a_proportion():
    assert exposure_fraction(0.0) == 0.0
    assert exposure_fraction(40.0) == 0.4
    assert exposure_fraction(100.0) == 1.0


def test_exposure_fraction_clamps_out_of_range_input():
    assert exposure_fraction(-10.0) == 0.0
    assert exposure_fraction(140.0) == 1.0


def test_disruption_days_takes_the_worst_hazard_present():
    """A corridor hit by both flood and seismic waits out the longer one."""
    assert disruption_days_range(ECONOMICS, ["flood", "seismic"], "high") == (10.0, 30.0)
    assert disruption_days_range(ECONOMICS, ["flood"], "high") == (3.0, 7.0)


def test_disruption_days_with_no_hazards_is_zero():
    assert disruption_days_range(ECONOMICS, [], "high") == (0.0, 0.0)


def test_unknown_hazard_type_is_skipped_not_fatal():
    assert disruption_days_range(ECONOMICS, ["meteor", "flood"], "low") == (0.5, 1.0)


def test_corridor_var_multiplies_through_the_whole_chain():
    lo, hi = corridor_var(
        throughput_tpd=100000.0, commodity="coal", exposure_score=50.0,
        days_range=(3.0, 7.0), economics=ECONOMICS)

    # lo: 100000 t/d * 85 USD/t * 3 d * 0.5 exposed * 0.15 uplift
    assert lo == pytest.approx(100000 * 85 * 3 * 0.5 * 0.15)
    # hi: 100000 t/d * 130 USD/t * 7 d * 0.5 exposed * 0.30 uplift
    assert hi == pytest.approx(100000 * 130 * 7 * 0.5 * 0.30)
    assert lo < hi


def test_zero_exposure_produces_zero_value_at_risk():
    assert corridor_var(100000.0, "coal", 0.0, (3.0, 7.0), ECONOMICS) == (0.0, 0.0)


def test_var_scales_linearly_with_exposure():
    half = corridor_var(100000.0, "coal", 50.0, (3.0, 7.0), ECONOMICS)
    full = corridor_var(100000.0, "coal", 100.0, (3.0, 7.0), ECONOMICS)
    assert full[0] == pytest.approx(half[0] * 2)
    assert full[1] == pytest.approx(half[1] * 2)


def test_unknown_commodity_raises_rather_than_silently_scoring_zero():
    with pytest.raises(KeyError):
        corridor_var(1000.0, "unobtainium", 50.0, (1.0, 2.0), ECONOMICS)


def test_aggregate_sums_lows_and_highs_independently():
    assert aggregate([(1.0, 2.0), (3.0, 4.0), (0.0, 0.5)]) == (4.0, 6.5)


def test_aggregate_of_nothing_is_zero():
    assert aggregate([]) == (0.0, 0.0)


@pytest.mark.parametrize("value,expected", [
    (0.0, "USD 0"),
    (940_000.0, "USD 0.9M"),
    (210_000_000.0, "USD 210M"),
    (1_100_000_000.0, "USD 1.1B"),
    (3_600_000_000.0, "USD 3.6B"),
])
def test_format_usd(value, expected):
    assert format_usd(value) == expected


def test_format_range_collapses_a_shared_unit():
    assert format_range((800_000_000.0, 1_500_000_000.0)) == "USD 0.8-1.5B"
    assert format_range((210_000_000.0, 340_000_000.0)) == "USD 210-340M"


def test_format_range_keeps_both_units_when_they_differ():
    assert format_range((900_000_000.0, 2_400_000_000.0)) == "USD 900M-2.4B"


def test_disclaimer_is_the_exact_required_string():
    assert DISCLAIMER == "Illustrative scenario · not audited actual savings."
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_value_at_risk.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.core.value_at_risk'`

- [ ] **Step 3: Write `dsi_command_center/core/value_at_risk.py`**

```python
"""Parametric value-at-risk.

    exposed_value   = throughput_tpd * price_per_tonne * disruption_days * exposure_fraction
    protected_value = exposed_value * protection_uplift

Every input is a [low, high] range drawn from registry/economics.yaml, so every
output is a range. `protection_uplift` -- the share of exposed value that
earlier warning actually preserves -- is an assumption, not a measurement.
Nothing here is audited.
"""

DISCLAIMER = "Illustrative scenario · not audited actual savings."


def exposure_fraction(score):
    """The share of a corridor's throughput actually at risk.

    This is the single value that carries the satellite observation into the
    money figure: it comes straight from the corridor exposure score.
    """
    return max(0.0, min(1.0, score / 100.0))


def disruption_days_range(economics, hazard_types, band):
    """Days of throughput lost, taking the worst hazard present.

    Hazards do not queue politely -- a corridor hit by both a flood and an
    earthquake waits out the longer of the two, it does not wait out the sum.
    Unknown hazard types are skipped rather than raising, so a registry that
    gains a hazard before economics.yaml does degrades instead of crashing.
    """
    table = economics["disruption_days"]
    candidates = [table[h][band] for h in hazard_types if h in table]
    if not candidates:
        return (0.0, 0.0)
    worst = max(candidates, key=lambda bounds: bounds[1])
    return (float(worst[0]), float(worst[1]))


def corridor_var(throughput_tpd, commodity, exposure_score, days_range, economics):
    """Protected-value range in USD for one corridor.

    Raises KeyError for an unknown commodity rather than scoring it at zero --
    a silent zero would quietly erase a commodity from the headline total.
    """
    price_lo, price_hi = economics["price_usd_per_tonne"][commodity]
    uplift_lo, uplift_hi = economics["protection_uplift"]
    fraction = exposure_fraction(exposure_score)
    days_lo, days_hi = days_range

    low = throughput_tpd * price_lo * days_lo * fraction * uplift_lo
    high = throughput_tpd * price_hi * days_hi * fraction * uplift_hi
    return (float(low), float(high))


def aggregate(ranges):
    """Sum a list of [low, high] ranges, lows with lows and highs with highs."""
    if not ranges:
        return (0.0, 0.0)
    return (
        float(sum(bounds[0] for bounds in ranges)),
        float(sum(bounds[1] for bounds in ranges)),
    )


def _scale(value):
    """Pick the display unit and divisor for a magnitude."""
    if value >= 1_000_000_000:
        return 1_000_000_000, "B"
    if value >= 1_000_000:
        return 1_000_000, "M"
    return 1, ""


def _digits(scaled, unit):
    """Billions read better with one decimal; millions read better whole."""
    if unit == "B":
        return f"{scaled:.1f}"
    if unit == "M":
        return f"{scaled:.0f}" if scaled >= 10 else f"{scaled:.1f}"
    return f"{scaled:.0f}"


def format_usd(value):
    """Render one figure for the wall, e.g. 'USD 1.1B'."""
    if value <= 0:
        return "USD 0"
    divisor, unit = _scale(value)
    return f"USD {_digits(value / divisor, unit)}{unit}"


def format_range(range_tuple):
    """Render a range, collapsing the unit when both bounds share one.

    'USD 0.8-1.5B' rather than 'USD 0.8B-1.5B'.
    """
    low, high = range_tuple
    if high <= 0:
        return "USD 0"

    low_divisor, low_unit = _scale(low) if low > 0 else _scale(high)
    high_divisor, high_unit = _scale(high)

    if low_unit == high_unit:
        return (f"USD {_digits(low / low_divisor, low_unit)}"
                f"-{_digits(high / high_divisor, high_unit)}{high_unit}")

    return (f"USD {_digits(low / low_divisor, low_unit)}{low_unit}"
            f"-{_digits(high / high_divisor, high_unit)}{high_unit}")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_value_at_risk.py -q`
Expected: PASS, 18 tests.

- [ ] **Step 5: Run the whole suite so far**

Run: `venv/bin/python -m pytest geo_core dsi_command_center -q`
Expected: PASS, no failures.

- [ ] **Step 6: Commit**

```bash
git add dsi_command_center/core/value_at_risk.py dsi_command_center/tests/test_value_at_risk.py
git commit -m "feat(dsi-cc): parametric value-at-risk model"
```

---

## Sprint 3 — Use-case scorers

All three scorers are pure: registry and metric dicts in, a scene payload dict out. No file I/O, no network, no `torch`. That is what makes them fast to test and what lets the pipeline swap in fixture data.

### Task 7: Use case 1 — Disaster corridor early warning

**Files:**
- Create: `dsi_command_center/usecases/__init__.py`
- Create: `dsi_command_center/usecases/uc1_disaster_corridor.py`
- Test: `dsi_command_center/tests/test_uc1.py`

**Interfaces:**
- Consumes: `core.corridor_graph.{active_hazards, asset_exposure, corridor_exposure}`, `core.value_at_risk.{corridor_var, disruption_days_range, aggregate, format_range, format_usd, DISCLAIMER}`, `core.status.{status_for, status_text}`.
- Produces: `usecases.uc1_disaster_corridor.score(registry, eo_signals, active_scenario_ids=()) -> dict` with keys `corridors` (list, sorted worst first), `assets_in_hazard`, `exposure_by_commodity`, `alerts`, `var_usd`, `mean_disruption_days`. Each corridor entry has `id`, `name`, `commodity`, `score`, `status`, `status_text`, `hazard_types`, `disruption_days`, `var_usd`, `var_label`.

- [ ] **Step 1: Write the failing test**

```python
# dsi_command_center/tests/test_uc1.py
import pytest

from dsi_command_center.core.models import (
    Asset, Corridor, HazardBand, Registry, Scenario, Segment,
)
from dsi_command_center.usecases import uc1_disaster_corridor as uc1

ECONOMICS = {
    "price_usd_per_tonne": {"coal": [85, 130], "cpo": [700, 1100],
                            "ferro_alloy": [1200, 1800]},
    "disruption_days": {
        "flood": {"low": [0.5, 1], "medium": [1, 3], "high": [3, 7]},
        "seismic": {"low": [1, 2], "medium": [3, 10], "high": [10, 30]},
    },
    "protection_uplift": [0.15, 0.30],
    "corridor_weights": {"max_segment": 0.7, "mean_segment": 0.3},
    "eo_gain": 0.4,
}


def _box(min_lon, min_lat, max_lon, max_lat):
    return {"type": "Polygon", "coordinates": [[
        [min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat],
        [min_lon, max_lat], [min_lon, min_lat]]]}


def _registry(hazard_bands, corridors, assets, scenarios=None):
    return Registry(
        assets={a.id: a for a in assets},
        corridors={c.id: c for c in corridors},
        hazards=hazard_bands,
        scenarios=scenarios or {},
        economics=ECONOMICS,
        hash="test00000000",
    )


def _asset(asset_id, lon, lat, commodity="coal", tpd=100000.0):
    return Asset(id=asset_id, name=asset_id.replace("_", " ").title(),
                 commodity=commodity, asset_type="mine", lon=lon, lat=lat,
                 throughput_tpd=tpd, source="test",
                 geometry=_box(lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01))


def _corridor(corridor_id, asset_ids, coords, commodity="coal", tpd=100000.0):
    return Corridor(id=corridor_id, name=corridor_id.replace("_", " ").title(),
                    commodity=commodity, asset_ids=asset_ids,
                    segments=[Segment(mode="barge", throughput_tpd=tpd,
                                      coordinates=coords)])


EXPOSED = _asset("exposed_mine", 100.0, 0.0)
SAFE = _asset("safe_mine", 130.0, -8.0)
FLOOD = HazardBand(hazard_type="flood", band="high",
                   geometry=_box(99.0, -1.0, 101.0, 1.0))


def test_corridors_are_ranked_worst_first():
    registry = _registry(
        [FLOOD],
        [_corridor("safe_route", ["safe_mine"], [[130.0, -8.0], [131.0, -8.0]]),
         _corridor("hot_route", ["exposed_mine"], [[99.9, 0.0], [100.1, 0.0]])],
        [EXPOSED, SAFE])

    result = uc1.score(registry, eo_signals={})
    assert [c["id"] for c in result["corridors"]] == ["hot_route", "safe_route"]
    assert result["corridors"][0]["status"] == "high"
    assert result["corridors"][1]["status"] == "clear"


def test_every_corridor_entry_carries_a_text_status_label():
    """Status must never be colour-only anywhere it reaches the wall."""
    registry = _registry([FLOOD],
                         [_corridor("hot_route", ["exposed_mine"],
                                    [[99.9, 0.0], [100.1, 0.0]])],
                         [EXPOSED])
    entry = uc1.score(registry, eo_signals={})["corridors"][0]
    assert entry["status_text"] == "High exposure"


def test_assets_in_hazard_counts_only_intersecting_assets():
    registry = _registry([FLOOD],
                         [_corridor("r", ["exposed_mine"], [[99.9, 0.0], [100.1, 0.0]])],
                         [EXPOSED, SAFE])
    assert uc1.score(registry, eo_signals={})["assets_in_hazard"] == 1


def test_clear_corridor_contributes_no_value_at_risk():
    registry = _registry([],
                         [_corridor("r", ["safe_mine"], [[130.0, -8.0], [131.0, -8.0]])],
                         [SAFE])
    result = uc1.score(registry, eo_signals={})
    assert result["var_usd"] == [0.0, 0.0]
    assert result["corridors"][0]["var_usd"] == [0.0, 0.0]


def test_total_var_is_the_sum_of_corridor_vars():
    registry = _registry(
        [FLOOD],
        [_corridor("a", ["exposed_mine"], [[99.9, 0.0], [100.1, 0.0]]),
         _corridor("b", ["exposed_mine"], [[99.8, 0.2], [100.2, 0.2]])],
        [EXPOSED])

    result = uc1.score(registry, eo_signals={})
    expected_lo = sum(c["var_usd"][0] for c in result["corridors"])
    expected_hi = sum(c["var_usd"][1] for c in result["corridors"])
    assert result["var_usd"] == pytest.approx([expected_lo, expected_hi])


def test_exposure_by_commodity_groups_and_takes_the_worst():
    cpo_asset = _asset("cpo_estate", 100.0, 0.5, commodity="cpo", tpd=3000.0)
    registry = _registry(
        [FLOOD],
        [_corridor("coal_route", ["exposed_mine"], [[99.9, 0.0], [100.1, 0.0]]),
         _corridor("cpo_route", ["cpo_estate"], [[130.0, -8.0], [131.0, -8.0]],
                   commodity="cpo", tpd=3000.0)],
        [EXPOSED, cpo_asset])

    by_commodity = uc1.score(registry, eo_signals={})["exposure_by_commodity"]
    assert by_commodity["coal"]["status"] == "high"
    assert by_commodity["cpo"]["status"] == "clear"


def test_alerts_are_generated_only_for_non_clear_corridors():
    registry = _registry(
        [FLOOD],
        [_corridor("hot_route", ["exposed_mine"], [[99.9, 0.0], [100.1, 0.0]]),
         _corridor("safe_route", ["safe_mine"], [[130.0, -8.0], [131.0, -8.0]])],
        [EXPOSED, SAFE])

    alerts = uc1.score(registry, eo_signals={})["alerts"]
    assert len(alerts) == 1
    assert "FLOOD" in alerts[0]
    assert "Hot Route" in alerts[0]
    assert "USD" in alerts[0]


def test_activating_a_scenario_raises_exposure_and_value_at_risk():
    scenario = Scenario(id="big_flood", name="Big Flood", hazard_type="flood",
                        band="high", window="",
                        geometry=_box(129.0, -9.0, 132.0, -7.0))
    registry = _registry(
        [], [_corridor("r", ["safe_mine"], [[130.0, -8.0], [131.0, -8.0]])],
        [SAFE], scenarios={"big_flood": scenario})

    baseline = uc1.score(registry, eo_signals={})
    escalated = uc1.score(registry, eo_signals={}, active_scenario_ids=["big_flood"])

    assert baseline["corridors"][0]["status"] == "clear"
    assert escalated["corridors"][0]["status"] == "high"
    assert escalated["var_usd"][1] > baseline["var_usd"][1]


def test_eo_signal_raises_value_at_risk_without_any_hazard_change():
    registry = _registry([FLOOD],
                         [_corridor("r", ["exposed_mine"], [[99.9, 0.0], [100.1, 0.0]])],
                         [EXPOSED])

    without = uc1.score(registry, eo_signals={})
    with_signal = uc1.score(registry, eo_signals={"r": 100.0})
    assert with_signal["var_usd"][1] > without["var_usd"][1]


def test_mean_disruption_days_averages_across_corridors():
    registry = _registry(
        [FLOOD],
        [_corridor("a", ["exposed_mine"], [[99.9, 0.0], [100.1, 0.0]]),
         _corridor("b", ["safe_mine"], [[130.0, -8.0], [131.0, -8.0]])],
        [EXPOSED, SAFE])

    result = uc1.score(registry, eo_signals={})
    per_corridor = [c["disruption_days"] for c in result["corridors"]]
    assert result["mean_disruption_days"] == pytest.approx(
        round(sum(per_corridor) / len(per_corridor), 1))


def test_empty_eo_signals_and_no_hazards_is_a_fully_clear_board():
    registry = _registry([],
                         [_corridor("r", ["safe_mine"], [[130.0, -8.0], [131.0, -8.0]])],
                         [SAFE])
    result = uc1.score(registry, eo_signals={})
    assert result["alerts"] == []
    assert result["assets_in_hazard"] == 0
    assert result["mean_disruption_days"] == 0.0
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_uc1.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.usecases'`

- [ ] **Step 3: Create the package and write the scorer**

```bash
mkdir -p dsi_command_center/usecases
touch dsi_command_center/usecases/__init__.py
```

```python
# dsi_command_center/usecases/uc1_disaster_corridor.py
"""Use case 1 -- Disaster corridor early warning.

Ranks supply corridors by hazard exposure, estimates the disruption each would
suffer, and converts that into a value-at-risk range. Pure: registry and
Earth-observation signals in, scene payload out.

The Earth-observation contribution lives in `eo_signals`, a per-corridor 0-100
score derived by the pipeline from observed standing water and fresh
disturbance near each route. Without it this use case would be a static GIS
overlay; with it, the wall reacts to what the satellite actually saw.
"""
from dsi_command_center.core.corridor_graph import (
    active_hazards, asset_exposure, corridor_exposure,
)
from dsi_command_center.core.status import status_text
from dsi_command_center.core.value_at_risk import (
    aggregate, corridor_var, disruption_days_range, format_range,
)

# Status is the display vocabulary; band is the economics.yaml key. "clear"
# still maps to the "low" disruption band -- a clear corridor is not a
# zero-risk corridor, it just carries the mildest disruption estimate.
BAND_FOR_STATUS = {"high": "high", "medium": "medium", "clear": "low"}


def _alert_line(corridor_entry):
    hazards = ", ".join(h.upper() for h in corridor_entry["hazard_types"]) or "EXPOSURE"
    return (f"{hazards} - {corridor_entry['name']} - "
            f"{corridor_entry['status_text']} - {corridor_entry['var_label']}")


def score(registry, eo_signals, active_scenario_ids=()):
    """Score every corridor and asset against the active hazard picture."""
    economics = registry.economics
    hazards = active_hazards(registry.hazards, registry.scenarios, active_scenario_ids)

    assets_in_hazard = sum(
        1 for asset in registry.assets.values()
        if asset_exposure(asset, hazards)["score"] > 0
    )

    corridor_entries = []
    for corridor in registry.corridors.values():
        exposure = corridor_exposure(
            corridor, hazards, eo_signals,
            economics["corridor_weights"], economics["eo_gain"],
        )
        band = BAND_FOR_STATUS[exposure["status"]]
        days_lo, days_hi = disruption_days_range(
            economics, exposure["hazard_types"], band)
        var = corridor_var(
            corridor.throughput_tpd, corridor.commodity,
            exposure["score"], (days_lo, days_hi), economics,
        )
        corridor_entries.append({
            "id": corridor.id,
            "name": corridor.name,
            "commodity": corridor.commodity,
            "score": exposure["score"],
            "status": exposure["status"],
            "status_text": status_text(exposure["status"]),
            "hazard_types": exposure["hazard_types"],
            "disruption_days": round((days_lo + days_hi) / 2, 1),
            "var_usd": [var[0], var[1]],
            "var_label": format_range(var),
        })

    corridor_entries.sort(key=lambda entry: entry["score"], reverse=True)

    by_commodity = {}
    for entry in corridor_entries:
        current = by_commodity.get(entry["commodity"])
        if current is None or entry["score"] > current["score"]:
            by_commodity[entry["commodity"]] = {
                "score": entry["score"],
                "status": entry["status"],
                "status_text": entry["status_text"],
            }

    total = aggregate([entry["var_usd"] for entry in corridor_entries])
    days = [entry["disruption_days"] for entry in corridor_entries]

    return {
        "corridors": corridor_entries,
        "assets_in_hazard": assets_in_hazard,
        "exposure_by_commodity": by_commodity,
        "alerts": [_alert_line(e) for e in corridor_entries if e["status"] != "clear"],
        "var_usd": [total[0], total[1]],
        "var_label": format_range(total),
        "mean_disruption_days": round(sum(days) / len(days), 1) if days else 0.0,
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_uc1.py -q`
Expected: PASS, 11 tests.

- [ ] **Step 5: Commit**

```bash
git add dsi_command_center/usecases dsi_command_center/tests/test_uc1.py
git commit -m "feat(dsi-cc): use case 1 disaster corridor early warning scorer"
```

---

### Task 8: Use case 2 — Land-use and operational change

**Files:**
- Create: `dsi_command_center/usecases/uc2_landuse_change.py`
- Test: `dsi_command_center/tests/test_uc2.py`

**Interfaces:**
- Consumes: `core.status.{status_for, status_text}`, `core.value_at_risk.{corridor_var, aggregate, format_range}`.
- Produces:
  - `usecases.uc2_landuse_change.SiteMetrics` — a `TypedDict`-shaped plain dict the pipeline supplies per site, with keys `growth_pct` (float), `growth_ha` (float), `pressure_mean` (float 0-100), `excursion_pct` (float 0-100), `stress_pct` (float 0-100).
  - `usecases.uc2_landuse_change.review_priority(metrics, weights) -> float` (0-100)
  - `usecases.uc2_landuse_change.score_site(asset, metrics, economics) -> dict`
  - `usecases.uc2_landuse_change.score(site_entries) -> dict` with keys `sites` (sorted worst first), `total_changed_ha`, `sites_for_review`, `var_usd`, `var_label`

- [ ] **Step 1: Write the failing test**

```python
# dsi_command_center/tests/test_uc2.py
import pytest

from dsi_command_center.core.models import Asset
from dsi_command_center.usecases import uc2_landuse_change as uc2

ECONOMICS = {
    "price_usd_per_tonne": {"coal": [85, 130], "cpo": [700, 1100],
                            "ferro_alloy": [1200, 1800]},
    "protection_uplift": [0.15, 0.30],
    "uc2_weights": {"growth": 0.4, "pressure": 0.2, "excursion": 0.3, "stress": 0.1},
    "change_disruption_days": {"clear": [0, 0.5], "medium": [0.5, 2], "high": [2, 6]},
}

WEIGHTS = ECONOMICS["uc2_weights"]


def _asset(asset_id="rokan_hulu", commodity="cpo", tpd=2400.0):
    return Asset(id=asset_id, name="Rokan Hulu Estate", commodity=commodity,
                 asset_type="plantation", lon=100.78, lat=0.98,
                 throughput_tpd=tpd, source="test",
                 geometry={"type": "Polygon", "coordinates": [[
                     [100.77, 0.97], [100.79, 0.97], [100.79, 0.99],
                     [100.77, 0.99], [100.77, 0.97]]]})


def _metrics(growth_pct=0.0, growth_ha=0.0, pressure_mean=0.0,
             excursion_pct=0.0, stress_pct=0.0):
    return {"growth_pct": growth_pct, "growth_ha": growth_ha,
            "pressure_mean": pressure_mean, "excursion_pct": excursion_pct,
            "stress_pct": stress_pct}


def test_a_site_with_no_change_scores_zero_priority():
    assert uc2.review_priority(_metrics(), WEIGHTS) == 0.0


def test_a_site_maxed_on_every_component_scores_one_hundred():
    metrics = _metrics(growth_pct=100.0, pressure_mean=100.0,
                       excursion_pct=100.0, stress_pct=100.0)
    assert uc2.review_priority(metrics, WEIGHTS) == 100.0


def test_growth_pct_above_one_hundred_is_clamped_not_unbounded():
    """A site that triples its footprint must not score 300."""
    metrics = _metrics(growth_pct=300.0)
    assert uc2.review_priority(metrics, WEIGHTS) == pytest.approx(40.0)


def test_priority_is_the_weighted_sum_of_its_components():
    metrics = _metrics(growth_pct=50.0, pressure_mean=20.0,
                       excursion_pct=80.0, stress_pct=10.0)
    expected = 0.4 * 50 + 0.2 * 20 + 0.3 * 80 + 0.1 * 10
    assert uc2.review_priority(metrics, WEIGHTS) == pytest.approx(expected)


def test_excursion_drives_priority_harder_than_stress():
    """Change outside the licensed AOI matters more than vegetation stress."""
    excursion_only = uc2.review_priority(_metrics(excursion_pct=100.0), WEIGHTS)
    stress_only = uc2.review_priority(_metrics(stress_pct=100.0), WEIGHTS)
    assert excursion_only > stress_only


def test_score_site_carries_a_text_status_and_the_raw_hectares():
    metrics = _metrics(growth_pct=90.0, growth_ha=412.0, pressure_mean=80.0,
                       excursion_pct=70.0, stress_pct=60.0)
    entry = uc2.score_site(_asset(), metrics, ECONOMICS)

    assert entry["site_id"] == "rokan_hulu"
    assert entry["changed_ha"] == 412.0
    assert entry["status"] == "high"
    assert entry["status_text"] == "High exposure"
    assert entry["var_usd"][1] > entry["var_usd"][0]


def test_a_quiet_site_produces_no_value_at_risk():
    entry = uc2.score_site(_asset(), _metrics(), ECONOMICS)
    assert entry["status"] == "clear"
    assert entry["var_usd"] == [0.0, 0.0]


def test_sites_are_ranked_worst_first_and_totals_add_up():
    hot = uc2.score_site(_asset("hot"), _metrics(
        growth_pct=95.0, growth_ha=400.0, pressure_mean=90.0,
        excursion_pct=90.0, stress_pct=90.0), ECONOMICS)
    quiet = uc2.score_site(_asset("quiet"), _metrics(growth_ha=12.0), ECONOMICS)

    result = uc2.score([quiet, hot])
    assert [s["site_id"] for s in result["sites"]] == ["hot", "quiet"]
    assert result["total_changed_ha"] == pytest.approx(412.0)
    assert result["sites_for_review"] == 1
    assert result["var_usd"][1] == pytest.approx(hot["var_usd"][1] + quiet["var_usd"][1])


def test_score_of_no_sites_is_an_empty_but_valid_payload():
    result = uc2.score([])
    assert result["sites"] == []
    assert result["total_changed_ha"] == 0.0
    assert result["sites_for_review"] == 0
    assert result["var_usd"] == [0.0, 0.0]
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_uc2.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.usecases.uc2_landuse_change'`

- [ ] **Step 3: Write `dsi_command_center/usecases/uc2_landuse_change.py`**

```python
"""Use case 2 -- Land-use, environmental footprint, and operational change.

Fuses four observed signals per site into one review priority, then converts
that priority into a value-at-risk range representing the operational cost of
leaving the change unmanaged.

Every component is clamped to 0-100 before weighting. Footprint growth in
particular is unbounded in nature -- a site can triple its footprint -- and an
unclamped component would let one site dominate the whole national picture.
"""
from dsi_command_center.core.status import status_for, status_text
from dsi_command_center.core.value_at_risk import (
    aggregate, corridor_var, format_range,
)

COMPONENT_KEYS = {
    "growth": "growth_pct",
    "pressure": "pressure_mean",
    "excursion": "excursion_pct",
    "stress": "stress_pct",
}


def _clamp(value):
    return max(0.0, min(100.0, float(value)))


def review_priority(metrics, weights):
    """Weighted 0-100 fusion of the four change components."""
    total = sum(
        weights[name] * _clamp(metrics.get(key, 0.0))
        for name, key in COMPONENT_KEYS.items()
    )
    return round(_clamp(total), 1)


def score_site(asset, metrics, economics):
    """Score one monitored site from its observed change metrics."""
    priority = review_priority(metrics, economics["uc2_weights"])
    status = status_for(priority)
    days_lo, days_hi = economics["change_disruption_days"][status]

    var = corridor_var(
        asset.throughput_tpd, asset.commodity, priority,
        (float(days_lo), float(days_hi)), economics,
    )

    return {
        "site_id": asset.id,
        "name": asset.name,
        "commodity": asset.commodity,
        "changed_ha": round(float(metrics.get("growth_ha", 0.0)), 1),
        "growth_pct": round(float(metrics.get("growth_pct", 0.0)), 1),
        "excursion_pct": round(float(metrics.get("excursion_pct", 0.0)), 1),
        "stress_pct": round(float(metrics.get("stress_pct", 0.0)), 1),
        "review_priority": priority,
        "status": status,
        "status_text": status_text(status),
        "var_usd": [var[0], var[1]],
        "var_label": format_range(var),
    }


def score(site_entries):
    """Aggregate per-site results into the use case 2 scene payload."""
    ranked = sorted(site_entries, key=lambda e: e["review_priority"], reverse=True)
    total = aggregate([entry["var_usd"] for entry in ranked])

    return {
        "sites": ranked,
        "total_changed_ha": round(sum(e["changed_ha"] for e in ranked), 1),
        "sites_for_review": sum(1 for e in ranked if e["status"] != "clear"),
        "var_usd": [total[0], total[1]],
        "var_label": format_range(total),
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_uc2.py -q`
Expected: PASS, 9 tests.

- [ ] **Step 5: Commit**

```bash
git add dsi_command_center/usecases/uc2_landuse_change.py dsi_command_center/tests/test_uc2.py
git commit -m "feat(dsi-cc): use case 2 land-use and operational change scorer"
```

---

### Task 9: Use case 3 — Port and export corridor bottleneck

**Files:**
- Create: `dsi_command_center/usecases/uc3_port_bottleneck.py`
- Test: `dsi_command_center/tests/test_uc3.py`

**Interfaces:**
- Consumes: `core.status.{status_for, status_text}`, `core.value_at_risk.{corridor_var, aggregate, format_range}`.
- Produces:
  - `usecases.uc3_port_bottleneck.bottleneck_score(metrics, weights) -> float` where `metrics` has keys `yard_change_pct`, `coastal_flood_pct`, `access_exposure`
  - `usecases.uc3_port_bottleneck.score_port(asset, metrics, economics) -> dict`
  - `usecases.uc3_port_bottleneck.score(port_entries) -> dict` with keys `ports`, `ports_clear`, `ports_total`, `var_usd`, `var_label`

- [ ] **Step 1: Write the failing test**

```python
# dsi_command_center/tests/test_uc3.py
import pytest

from dsi_command_center.core.models import Asset
from dsi_command_center.usecases import uc3_port_bottleneck as uc3

ECONOMICS = {
    "price_usd_per_tonne": {"coal": [85, 130], "cpo": [700, 1100],
                            "ferro_alloy": [1200, 1800]},
    "protection_uplift": [0.15, 0.30],
    "uc3_weights": {"yard_change": 0.3, "coastal_flood": 0.4, "access": 0.3},
    "bottleneck_disruption_days": {"clear": [0, 1], "medium": [1, 4], "high": [4, 12]},
}

WEIGHTS = ECONOMICS["uc3_weights"]


def _port(asset_id="tarahan_terminal", commodity="coal", tpd=70000.0):
    return Asset(id=asset_id, name="Tarahan Coal Terminal", commodity=commodity,
                 asset_type="port", lon=105.3167, lat=-5.5333,
                 throughput_tpd=tpd, source="test",
                 geometry={"type": "Polygon", "coordinates": [[
                     [105.30, -5.55], [105.33, -5.55], [105.33, -5.52],
                     [105.30, -5.52], [105.30, -5.55]]]})


def _metrics(yard_change_pct=0.0, coastal_flood_pct=0.0, access_exposure=0.0):
    return {"yard_change_pct": yard_change_pct,
            "coastal_flood_pct": coastal_flood_pct,
            "access_exposure": access_exposure}


def test_a_clear_port_scores_zero():
    assert uc3.bottleneck_score(_metrics(), WEIGHTS) == 0.0


def test_coastal_flooding_is_the_heaviest_single_driver():
    flood = uc3.bottleneck_score(_metrics(coastal_flood_pct=100.0), WEIGHTS)
    yard = uc3.bottleneck_score(_metrics(yard_change_pct=100.0), WEIGHTS)
    access = uc3.bottleneck_score(_metrics(access_exposure=100.0), WEIGHTS)
    assert flood > yard
    assert flood > access


def test_bottleneck_score_is_the_weighted_sum():
    metrics = _metrics(yard_change_pct=40.0, coastal_flood_pct=60.0,
                       access_exposure=20.0)
    expected = 0.3 * 40 + 0.4 * 60 + 0.3 * 20
    assert uc3.bottleneck_score(metrics, WEIGHTS) == pytest.approx(expected)


def test_components_are_clamped_to_one_hundred():
    assert uc3.bottleneck_score(_metrics(yard_change_pct=500.0), WEIGHTS) == pytest.approx(30.0)


def test_score_port_reports_days_to_clear_and_a_text_status():
    entry = uc3.score_port(_port(), _metrics(
        yard_change_pct=80.0, coastal_flood_pct=90.0, access_exposure=70.0), ECONOMICS)

    assert entry["status"] == "high"
    assert entry["status_text"] == "High exposure"
    assert entry["days_to_clear"] == pytest.approx(8.0)  # midpoint of [4, 12]
    assert entry["var_usd"][1] > 0


def test_a_clear_port_has_no_value_at_risk():
    entry = uc3.score_port(_port(), _metrics(), ECONOMICS)
    assert entry["status"] == "clear"
    assert entry["var_usd"] == [0.0, 0.0]


def test_proxy_metrics_are_labelled_as_proxies_in_the_payload():
    """The wall must never present an area proxy as a vessel or truck count."""
    entry = uc3.score_port(_port(), _metrics(yard_change_pct=30.0), ECONOMICS)
    assert "proxy" in entry["yard_change_note"].lower()


def test_ports_are_ranked_worst_first_with_a_clear_count():
    hot = uc3.score_port(_port("hot"), _metrics(
        yard_change_pct=90.0, coastal_flood_pct=90.0, access_exposure=90.0), ECONOMICS)
    quiet = uc3.score_port(_port("quiet"), _metrics(), ECONOMICS)
    mid = uc3.score_port(_port("mid"), _metrics(coastal_flood_pct=100.0,
                                                access_exposure=50.0), ECONOMICS)

    result = uc3.score([quiet, hot, mid])
    assert [p["site_id"] for p in result["ports"]] == ["hot", "mid", "quiet"]
    assert result["ports_total"] == 3
    assert result["ports_clear"] == 1
    assert result["var_usd"][1] == pytest.approx(
        hot["var_usd"][1] + mid["var_usd"][1] + quiet["var_usd"][1])


def test_score_of_no_ports_is_an_empty_but_valid_payload():
    result = uc3.score([])
    assert result["ports"] == []
    assert result["ports_total"] == 0
    assert result["ports_clear"] == 0
    assert result["var_usd"] == [0.0, 0.0]
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_uc3.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.usecases.uc3_port_bottleneck'`

- [ ] **Step 3: Write `dsi_command_center/usecases/uc3_port_bottleneck.py`**

```python
"""Use case 3 -- Port, coastal, and export corridor bottleneck early warning.

Two of the three components are AREA PROXIES and are labelled as such in the
payload that reaches the wall. Sentinel-2 at 10 m cannot resolve individual
vessels, trucks, or stockpile piles. What it can measure is how much of the
port's yard footprint changed and how much of the port area is under water.
Presenting either as a vessel or truck count would be a lie, so the payload
carries the caveat alongside the number.
"""
from dsi_command_center.core.status import status_for, status_text
from dsi_command_center.core.value_at_risk import (
    aggregate, corridor_var, format_range,
)

YARD_CHANGE_NOTE = (
    "Area proxy for loading activity. Sentinel-2 at 10 m cannot resolve "
    "individual piles or vessels."
)
QUEUE_NOTE = (
    "Area proxy for queue build-up in laydown zones. Not a truck count."
)

COMPONENT_KEYS = {
    "yard_change": "yard_change_pct",
    "coastal_flood": "coastal_flood_pct",
    "access": "access_exposure",
}


def _clamp(value):
    return max(0.0, min(100.0, float(value)))


def bottleneck_score(metrics, weights):
    """Weighted 0-100 fusion of yard change, coastal flooding, and access."""
    total = sum(
        weights[name] * _clamp(metrics.get(key, 0.0))
        for name, key in COMPONENT_KEYS.items()
    )
    return round(_clamp(total), 1)


def score_port(asset, metrics, economics):
    """Score one export terminal."""
    score_value = bottleneck_score(metrics, economics["uc3_weights"])
    status = status_for(score_value)
    days_lo, days_hi = economics["bottleneck_disruption_days"][status]

    var = corridor_var(
        asset.throughput_tpd, asset.commodity, score_value,
        (float(days_lo), float(days_hi)), economics,
    )

    return {
        "site_id": asset.id,
        "name": asset.name,
        "commodity": asset.commodity,
        "bottleneck_score": score_value,
        "status": status,
        "status_text": status_text(status),
        "yard_change_pct": round(_clamp(metrics.get("yard_change_pct", 0.0)), 1),
        "yard_change_note": YARD_CHANGE_NOTE,
        "coastal_flood_pct": round(_clamp(metrics.get("coastal_flood_pct", 0.0)), 1),
        "access_exposure": round(_clamp(metrics.get("access_exposure", 0.0)), 1),
        "queue_note": QUEUE_NOTE,
        "days_to_clear": round((float(days_lo) + float(days_hi)) / 2, 1),
        "var_usd": [var[0], var[1]],
        "var_label": format_range(var),
    }


def score(port_entries):
    """Aggregate per-port results into the use case 3 scene payload."""
    ranked = sorted(port_entries, key=lambda e: e["bottleneck_score"], reverse=True)
    total = aggregate([entry["var_usd"] for entry in ranked])

    return {
        "ports": ranked,
        "ports_total": len(ranked),
        "ports_clear": sum(1 for e in ranked if e["status"] == "clear"),
        "var_usd": [total[0], total[1]],
        "var_label": format_range(total),
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_uc3.py -q`
Expected: PASS, 9 tests.

- [ ] **Step 5: Run the full suite**

Run: `venv/bin/python -m pytest geo_core dsi_command_center -q`
Expected: PASS, no failures.

- [ ] **Step 6: Commit**

```bash
git add dsi_command_center/usecases/uc3_port_bottleneck.py dsi_command_center/tests/test_uc3.py
git commit -m "feat(dsi-cc): use case 3 port and export bottleneck scorer"
```

---

## Sprint 4 — Pipeline

### Task 10: Extract generic Sentinel-2 ingestion, then fetch imagery per asset

`dsi_demo/download_dsi_data.py` already contains a working, domain-free Sentinel-2 tile downloader wrapped in DSI-specific looping. Extracting the downloader into `geo_core` avoids duplicating roughly a hundred lines of STAC and reprojection logic into the new pipeline.

**Files:**
- Move: `dsi_demo/geo_utils.py` → `geo_core/geo_utils.py`
- Create: `geo_core/s2_ingest.py`
- Modify: `dsi_demo/download_dsi_data.py` (delete the extracted functions, import them instead)
- Create: `dsi_command_center/pipeline/__init__.py`, `dsi_command_center/pipeline/fetch_imagery.py`
- Test: `dsi_command_center/tests/test_fetch_imagery.py`

**Interfaces:**
- Consumes: `core.registry.load_registry`, `core.models.Asset`.
- Produces:
  - `geo_core.geo_utils.latlon_to_utm(lat, lon) -> (epsg, utm_x, utm_y)`
  - `geo_core.s2_ingest.search_sentinel2(client, lat, lon, date_range, max_cloud) -> pystac.Item | None`
  - `geo_core.s2_ingest.download_tile(item, lat, lon, output_path, tile_size=224, pixel_res=10) -> str | None`
  - `geo_core.s2_ingest.fetch_s2_tile(lat, lon, date_range, output_path, max_cloud=15) -> str | None`
  - `dsi_command_center.pipeline.fetch_imagery.tile_paths(data_dir, asset_id) -> dict` with keys `t0`, `t1`, `sar`
  - `dsi_command_center.pipeline.fetch_imagery.fetch_all(registry, data_dir, date_range_t0, date_range_t1, skip_existing=True) -> dict` mapping `asset_id` to the same three-key dict, with `None` for any tile that could not be fetched
  - Module constants `DATE_RANGE_T0 = "2023-06-01/2023-12-31"`, `DATE_RANGE_T1 = "2025-06-01/2026-06-30"`

- [ ] **Step 1: Write the failing test**

Network calls are not exercised here. What is tested is the path contract and the skip/failure bookkeeping that the rest of the pipeline depends on.

```python
# dsi_command_center/tests/test_fetch_imagery.py
import os

from dsi_command_center.core.models import Asset, Registry
from dsi_command_center.pipeline import fetch_imagery


def _asset(asset_id, lon=100.0, lat=0.0):
    return Asset(id=asset_id, name=asset_id, commodity="coal", asset_type="mine",
                 lon=lon, lat=lat, throughput_tpd=1000.0, source="test",
                 geometry={"type": "Polygon", "coordinates": [[
                     [lon - 0.01, lat - 0.01], [lon + 0.01, lat - 0.01],
                     [lon + 0.01, lat + 0.01], [lon - 0.01, lat + 0.01],
                     [lon - 0.01, lat - 0.01]]]})


def _registry(assets):
    return Registry(assets={a.id: a for a in assets}, corridors={}, hazards=[],
                    scenarios={}, economics={}, hash="test00000000")


def test_tile_paths_are_derived_from_the_asset_id(tmp_path):
    paths = fetch_imagery.tile_paths(str(tmp_path), "kideco_paser")
    assert paths["t0"].endswith("kideco_paser_t0_s2l2a.tif")
    assert paths["t1"].endswith("kideco_paser_t1_s2l2a.tif")
    assert paths["sar"].endswith("kideco_paser_t1_s1grd.tif")
    assert all(p.startswith(str(tmp_path)) for p in paths.values())


def test_existing_tiles_are_reported_without_any_download(tmp_path, monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("fetch attempted despite skip_existing and a present file")

    monkeypatch.setattr(fetch_imagery, "fetch_s2_tile", explode)
    monkeypatch.setattr(fetch_imagery, "fetch_sar_tile", explode)

    paths = fetch_imagery.tile_paths(str(tmp_path), "site_a")
    for path in paths.values():
        open(path, "wb").close()

    result = fetch_imagery.fetch_all(_registry([_asset("site_a")]), str(tmp_path),
                                     "2023-01-01/2023-12-31", "2025-01-01/2025-12-31")
    assert result["site_a"] == paths


def test_a_failed_download_records_none_instead_of_aborting_the_run(tmp_path, monkeypatch):
    """One unavailable scene must not cost the wall its other eleven sites."""
    monkeypatch.setattr(fetch_imagery, "fetch_s2_tile", lambda *a, **k: None)
    monkeypatch.setattr(fetch_imagery, "fetch_sar_tile", lambda *a, **k: None)

    registry = _registry([_asset("site_a"), _asset("site_b", lon=101.0)])
    result = fetch_imagery.fetch_all(registry, str(tmp_path),
                                     "2023-01-01/2023-12-31", "2025-01-01/2025-12-31")

    assert set(result) == {"site_a", "site_b"}
    assert result["site_a"] == {"t0": None, "t1": None, "sar": None}


def test_a_successful_download_records_the_written_path(tmp_path, monkeypatch):
    def fake_s2(lat, lon, date_range, output_path, max_cloud=15):
        open(output_path, "wb").close()
        return output_path

    def fake_sar(lat, lon, date_range, output_path):
        open(output_path, "wb").close()
        return output_path

    monkeypatch.setattr(fetch_imagery, "fetch_s2_tile", fake_s2)
    monkeypatch.setattr(fetch_imagery, "fetch_sar_tile", fake_sar)

    result = fetch_imagery.fetch_all(_registry([_asset("site_a")]), str(tmp_path),
                                     "2023-01-01/2023-12-31", "2025-01-01/2025-12-31")

    assert result["site_a"]["t0"].endswith("site_a_t0_s2l2a.tif")
    assert os.path.exists(result["site_a"]["t1"])


def test_default_date_ranges_are_bitemporal_and_ordered():
    t0_start = fetch_imagery.DATE_RANGE_T0.split("/")[0]
    t1_start = fetch_imagery.DATE_RANGE_T1.split("/")[0]
    assert t0_start < t1_start
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/venv/bin/python -m pytest dsi_command_center/tests/test_fetch_imagery.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.pipeline'`

- [ ] **Step 3: Move `geo_utils.py` into `geo_core`**

```bash
git mv dsi_demo/geo_utils.py geo_core/geo_utils.py
grep -rl "dsi_demo\.geo_utils" --include="*.py" . \
  | xargs sed -i '' -e 's/from dsi_demo\.geo_utils/from geo_core.geo_utils/'
grep -rn "dsi_demo\.geo_utils" --include="*.py" .
```

Expected: the final grep prints nothing.

Update the docstring's first line in `geo_core/geo_utils.py` to drop the DSI reference:

```python
"""Shared lon/lat <-> local UTM projection helper for satellite tiles."""
```

- [ ] **Step 4: Create `geo_core/s2_ingest.py` by moving the generic functions out of `dsi_demo/download_dsi_data.py`**

Open `dsi_demo/download_dsi_data.py` and move `search_sentinel2` and `download_tile` verbatim into a new `geo_core/s2_ingest.py`, together with the constants they use (`BAND_KEYS`, `BAND_NAMES`, `TILE_SIZE`, `PIXEL_RES`, `TILE_EXTENT`, `MAX_CLOUD_COVER`) and their imports. Then add the wrapper below and this module docstring:

```python
"""Generic Sentinel-2 L2A tile ingestion from the Element84 earth-search STAC
catalog.

Extracted from dsi_demo/download_dsi_data.py so more than one demo can share
one downloader. Domain-free: callers supply the point, the date range, and the
output path.
"""
```

Add at the end of `geo_core/s2_ingest.py`:

```python
STAC_URL = "https://earth-search.aws.element84.com/v1"


def fetch_s2_tile(lat, lon, date_range, output_path, max_cloud=MAX_CLOUD_COVER):
    """Search, download, and write one 12-band Sentinel-2 tile.

    Returns the output path, or None when no usable scene exists for the
    point and date range. Returning None rather than raising lets a batch
    run lose one site without losing the other eleven.
    """
    from pystac_client import Client

    client = Client.open(STAC_URL)
    item = search_sentinel2(client, lat, lon, date_range, max_cloud)
    if item is None:
        return None
    return download_tile(item, lat, lon, output_path)
```

In `dsi_demo/download_dsi_data.py`, delete the moved functions and constants and add:

```python
from geo_core.s2_ingest import (
    BAND_KEYS, BAND_NAMES, MAX_CLOUD_COVER, PIXEL_RES, TILE_EXTENT, TILE_SIZE,
    download_tile, search_sentinel2,
)
```

Remove any now-unused imports from `dsi_demo/download_dsi_data.py` (`numpy`, `rasterio`, `pyproj`, `pystac_client`, and the `rasterio.*` helpers are likely to become unused — check each before deleting).

- [ ] **Step 5: Verify both modules still import cleanly**

Run: `venv/bin/python -c "import geo_core.s2_ingest, geo_core.geo_utils, dsi_demo.download_dsi_data; print('ok')"`
Expected: `ok`

Run: `venv/bin/python -m pytest geo_core dsi_demo -q`
Expected: PASS, same count as before.

- [ ] **Step 6: Write `dsi_command_center/pipeline/fetch_imagery.py`**

```python
"""Fetch bitemporal Sentinel-2 and current-date Sentinel-1 tiles for every
monitored asset.

A missing scene is recorded as None and the run continues. Losing one site to
cloud cover must never cost the wall its other eleven.
"""
import os

from geo_core.s2_ingest import fetch_s2_tile
from geo_core.sar_ingest import fetch_sar_tile

DATE_RANGE_T0 = "2023-06-01/2023-12-31"  # baseline
DATE_RANGE_T1 = "2025-06-01/2026-06-30"  # current


def tile_paths(data_dir, asset_id):
    """The three tile paths for one asset. The only place these names are built."""
    return {
        "t0": os.path.join(data_dir, f"{asset_id}_t0_s2l2a.tif"),
        "t1": os.path.join(data_dir, f"{asset_id}_t1_s2l2a.tif"),
        "sar": os.path.join(data_dir, f"{asset_id}_t1_s1grd.tif"),
    }


def _fetch_one(asset, paths, date_range_t0, date_range_t1, skip_existing):
    resolved = {}

    for key, date_range in (("t0", date_range_t0), ("t1", date_range_t1)):
        path = paths[key]
        if skip_existing and os.path.exists(path):
            resolved[key] = path
            continue
        print(f"  {asset.id} {key}: fetching Sentinel-2 for {date_range}")
        resolved[key] = fetch_s2_tile(asset.lat, asset.lon, date_range, path)

    sar_path = paths["sar"]
    if skip_existing and os.path.exists(sar_path):
        resolved["sar"] = sar_path
    else:
        print(f"  {asset.id} sar: fetching Sentinel-1 for {date_range_t1}")
        resolved["sar"] = fetch_sar_tile(asset.lat, asset.lon, date_range_t1, sar_path)

    return resolved


def fetch_all(registry, data_dir, date_range_t0=DATE_RANGE_T0,
              date_range_t1=DATE_RANGE_T1, skip_existing=True):
    """Fetch every tile for every asset. Returns asset_id -> {t0, t1, sar}."""
    os.makedirs(data_dir, exist_ok=True)

    fetched = {}
    for asset in registry.assets.values():
        paths = tile_paths(data_dir, asset.id)
        fetched[asset.id] = _fetch_one(
            asset, paths, date_range_t0, date_range_t1, skip_existing)

    missing = sum(1 for tiles in fetched.values() for path in tiles.values() if path is None)
    if missing:
        print(f"[fetch_imagery] {missing} tile(s) unavailable; those panels will "
              "render an 'imagery unavailable' state.")
    return fetched
```

- [ ] **Step 7: Create the package init and run the tests**

```bash
mkdir -p dsi_command_center/pipeline
touch dsi_command_center/pipeline/__init__.py
venv/bin/python -m pytest dsi_command_center/tests/test_fetch_imagery.py -q
```

Expected: PASS, 5 tests.

- [ ] **Step 8: Commit**

```bash
git add geo_core dsi_demo dsi_command_center/pipeline dsi_command_center/tests/test_fetch_imagery.py
git commit -m "refactor: share Sentinel-2 ingestion via geo_core, add dsi-cc imagery fetch"
```

---

### Task 11: TerraMind inference and metric extraction

**Files:**
- Create: `dsi_command_center/core/lulc.py`
- Create: `dsi_command_center/pipeline/analyze.py`
- Test: `dsi_command_center/tests/test_analyze_metrics.py`

**Interfaces:**
- Consumes: `geo_core.change_detection.{compute_footprint_growth, compute_class_area_delta}`, `geo_core.composite_score.{compute_disturbance_pressure, compute_boundary_excursion}`, `geo_core.boundary_utils.rasterize_boundary_mask`.
- Produces:
  - `core.lulc.LULC_CLASSES` dict, `DISTURBANCE_CLASSES = {6, 7, 8}`, `WATER_CLASS = 1`, `FLOODED_VEG_CLASS = 4`, `TREES_CLASS = 2`, `PIXEL_AREA_HA = 0.01`
  - `pipeline.analyze.CommandCenterAnalyzer(model_size="base", device=None, timesteps=6)` with `.generate(tensor, input_modality="S2L2A", output_modalities=None)` and `.classify_pair(t0_tensor, t1_tensor) -> (np.ndarray, np.ndarray)`
  - `pipeline.analyze.extract_lulc_classes(lulc_tensor) -> np.ndarray` (2D int)
  - `pipeline.analyze.site_change_metrics(lulc_t0, lulc_t1, boundary_mask=None) -> dict` with keys `growth_ha`, `growth_pct`, `pressure_mean`, `excursion_pct`, `stress_pct`, `new_disturbance_mask`
  - `pipeline.analyze.port_metrics(lulc_t0, lulc_t1, coastal_susceptibility, access_exposure) -> dict` with keys `yard_change_pct`, `coastal_flood_pct`, `access_exposure`
  - `pipeline.analyze.eo_signal_for_site(lulc_t1) -> float` (0-100)

- [ ] **Step 1: Write the failing test**

The metric extractors are pure array functions and get real tests. `CommandCenterAnalyzer` wraps a multi-gigabyte model and is covered by an import smoke check only.

```python
# dsi_command_center/tests/test_analyze_metrics.py
import numpy as np
import pytest

from dsi_command_center.core.lulc import (
    DISTURBANCE_CLASSES, FLOODED_VEG_CLASS, PIXEL_AREA_HA, TREES_CLASS, WATER_CLASS,
)
from dsi_command_center.pipeline.analyze import (
    eo_signal_for_site, extract_lulc_classes, port_metrics, site_change_metrics,
)

SIZE = 10
PIXELS = SIZE * SIZE


def _uniform(class_id):
    return np.full((SIZE, SIZE), class_id, dtype=np.int64)


def _with_patch(base_class, patch_class, rows, cols):
    grid = _uniform(base_class)
    grid[:rows, :cols] = patch_class
    return grid


def test_extract_lulc_classes_reduces_a_logit_tensor_to_class_ids():
    logits = np.zeros((1, 10, SIZE, SIZE), dtype=np.float32)
    logits[0, 7] = 5.0  # built area wins everywhere
    assert extract_lulc_classes(logits).shape == (SIZE, SIZE)
    assert np.all(extract_lulc_classes(logits) == 7)


def test_extract_lulc_classes_passes_through_a_2d_class_map():
    grid = _uniform(3)
    np.testing.assert_array_equal(extract_lulc_classes(grid), grid)


def test_no_change_between_dates_yields_zero_growth():
    grid = _uniform(TREES_CLASS)
    metrics = site_change_metrics(grid, grid.copy())
    assert metrics["growth_ha"] == 0.0
    assert metrics["growth_pct"] == 0.0


def test_forest_cleared_to_bare_ground_registers_as_growth():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=5, cols=SIZE)  # half the tile goes bare
    metrics = site_change_metrics(t0, t1)

    assert metrics["growth_ha"] == pytest.approx(50 * PIXEL_AREA_HA)
    assert metrics["pressure_mean"] > 0


def test_change_inside_the_boundary_produces_no_excursion():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=5, cols=SIZE)
    boundary = np.zeros((SIZE, SIZE), dtype=bool)
    boundary[:5, :] = True  # boundary covers exactly the disturbed half

    assert site_change_metrics(t0, t1, boundary)["excursion_pct"] == 0.0


def test_change_outside_the_boundary_is_reported_as_excursion():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=5, cols=SIZE)
    boundary = np.zeros((SIZE, SIZE), dtype=bool)
    boundary[5:, :] = True  # boundary covers the untouched half

    assert site_change_metrics(t0, t1, boundary)["excursion_pct"] == 100.0


def test_no_boundary_supplied_means_no_excursion_claim():
    """Absent a licensed boundary, the scorer must not invent a violation."""
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=5, cols=SIZE)
    assert site_change_metrics(t0, t1, None)["excursion_pct"] == 0.0


def test_flooded_vegetation_appearing_raises_the_stress_signal():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, FLOODED_VEG_CLASS, rows=3, cols=SIZE)
    metrics = site_change_metrics(t0, t1)
    assert metrics["stress_pct"] == pytest.approx(30.0)


def test_eo_signal_rises_with_observed_water_and_disturbance():
    dry = eo_signal_for_site(_uniform(TREES_CLASS))
    wet = eo_signal_for_site(_with_patch(TREES_CLASS, WATER_CLASS, rows=5, cols=SIZE))
    assert dry == 0.0
    assert wet == pytest.approx(50.0)


def test_eo_signal_is_bounded_at_one_hundred():
    assert eo_signal_for_site(_uniform(WATER_CLASS)) == 100.0


def test_port_metrics_report_yard_change_and_coastal_flooding():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=2, cols=SIZE)
    metrics = port_metrics(t0, t1, coastal_susceptibility=55.0, access_exposure=30.0)

    assert metrics["yard_change_pct"] > 0
    assert metrics["access_exposure"] == 30.0
    assert 0 <= metrics["coastal_flood_pct"] <= 100


def test_flooded_port_scores_higher_than_a_dry_one():
    dry_t1 = _uniform(TREES_CLASS)
    wet_t1 = _with_patch(TREES_CLASS, WATER_CLASS, rows=6, cols=SIZE)
    t0 = _uniform(TREES_CLASS)

    dry = port_metrics(t0, dry_t1, coastal_susceptibility=55.0, access_exposure=0.0)
    wet = port_metrics(t0, wet_t1, coastal_susceptibility=55.0, access_exposure=0.0)
    assert wet["coastal_flood_pct"] > dry["coastal_flood_pct"]


def test_disturbance_classes_match_the_documented_proxy_set():
    assert DISTURBANCE_CLASSES == {6, 7, 8}
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_analyze_metrics.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.core.lulc'`

- [ ] **Step 3: Write `dsi_command_center/core/lulc.py`**

```python
"""TerraMind's land-cover scheme and the proxy classes this project reads from it.

TerraMind emits ESA WorldCover-style classes. There is no mining, smelter, or
stockpile class, so bare ground, built area, and scrub stand in as a
"disturbed footprint" proxy for extraction, clearing, and yard activity. That
substitution is the single largest interpretive assumption in the pipeline.
"""

LULC_CLASSES = {
    0: "No Data", 1: "Water", 2: "Trees", 3: "Grass", 4: "Flooded Vegetation",
    5: "Crops", 6: "Scrub/Shrub", 7: "Built Area", 8: "Bare Ground", 9: "Snow/Ice",
}

DISTURBANCE_CLASSES = {6, 7, 8}

WATER_CLASS = 1
TREES_CLASS = 2
FLOODED_VEG_CLASS = 4

PIXEL_AREA_HA = 0.01  # one Sentinel-2 10 m pixel = 100 m^2
```

- [ ] **Step 4: Write `dsi_command_center/pipeline/analyze.py`**

```python
"""TerraMind inference and the metric extraction that feeds the three scorers.

The analyzer wraps terratorch's TerraMind generation registry. Everything below
`extract_lulc_classes` is a pure array function so the metrics can be tested
without loading a multi-gigabyte model.
"""
import io
import sys

import numpy as np

from dsi_command_center.core.lulc import (
    DISTURBANCE_CLASSES, FLOODED_VEG_CLASS, PIXEL_AREA_HA, WATER_CLASS,
)
from geo_core.change_detection import compute_footprint_growth
from geo_core.composite_score import (
    compute_boundary_excursion, compute_disturbance_pressure,
)


def select_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class CommandCenterAnalyzer:
    """Wraps TerraMind generation models for the command-center pipeline.

    Mirrors dsi_demo.dsi_analysis.DSITerraMindAnalyzer rather than importing it,
    because the two apps deploy as independent Spaces and must not couple.
    """

    def __init__(self, model_size="base", device=None, timesteps=6):
        self.device = device or select_device()
        self.model_size = model_size
        self.timesteps = timesteps
        self._models = {}
        print(f"[dsi-cc] Device: {self.device} | terramind_v1_{model_size}_generate")

    def _get_model(self, input_modalities, output_modalities):
        from terratorch.registry import FULL_MODEL_REGISTRY

        key = (tuple(input_modalities), tuple(output_modalities))
        if key not in self._models:
            model = FULL_MODEL_REGISTRY.build(
                f"terramind_v1_{self.model_size}_generate",
                modalities=input_modalities, output_modalities=output_modalities,
                pretrained=True, standardize=True,
            )
            self._models[key] = model.to(self.device).eval()
        return self._models[key]

    def generate(self, input_tensor, input_modality="S2L2A", output_modalities=None):
        import torch

        output_modalities = output_modalities or ["LULC"]
        model = self._get_model([input_modality], output_modalities)

        with torch.no_grad():
            original_stderr = sys.stderr
            try:
                sys.stderr = io.StringIO()  # terratorch's progress bars are noisy in batch
                return model(input_tensor.to(self.device),
                             verbose=False, timesteps=self.timesteps)
            finally:
                sys.stderr = original_stderr

    def classify_pair(self, t0_tensor, t1_tensor):
        """Classify both dates, returning (lulc_t0, lulc_t1) as 2D class maps."""
        return (
            extract_lulc_classes(self.generate(t0_tensor)),
            extract_lulc_classes(self.generate(t1_tensor)),
        )


def extract_lulc_classes(lulc_tensor):
    """Reduce whatever TerraMind returned to a 2D array of class IDs."""
    data = lulc_tensor
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    if isinstance(data, dict):
        data = next(iter(data.values()))
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
    data = np.asarray(data)

    if data.ndim == 4:      # (batch, classes, h, w)
        return data[0].argmax(axis=0)
    if data.ndim == 3:      # (classes, h, w)
        return data.argmax(axis=0)
    return data             # already (h, w)


def _fraction_pct(mask):
    return round(float(mask.sum()) / mask.size * 100.0, 1) if mask.size else 0.0


def site_change_metrics(lulc_t0, lulc_t1, boundary_mask=None):
    """Extract the four use case 2 components from a classified date pair."""
    growth = compute_footprint_growth(
        lulc_t0, lulc_t1, PIXEL_AREA_HA, DISTURBANCE_CLASSES)
    new_mask = growth["new_disturbance_mask"]

    pressure = compute_disturbance_pressure(new_mask)
    pressure_mean = round(float(pressure.mean()), 1)

    if boundary_mask is None:
        excursion_pct = 0.0
    else:
        excursion_pct = compute_boundary_excursion(
            new_mask, boundary_mask, PIXEL_AREA_HA)["outside_pct"]

    stress_now = np.isin(lulc_t1, [FLOODED_VEG_CLASS])
    stress_before = np.isin(lulc_t0, [FLOODED_VEG_CLASS])
    stress_pct = max(0.0, _fraction_pct(stress_now) - _fraction_pct(stress_before))

    return {
        "growth_ha": growth["growth_ha"],
        "growth_pct": growth["growth_pct"],
        "pressure_mean": pressure_mean,
        "excursion_pct": excursion_pct,
        "stress_pct": stress_pct,
        "new_disturbance_mask": new_mask,
    }


def eo_signal_for_site(lulc_t1):
    """0-100 observed-condition signal: standing water plus flooded vegetation.

    Feeds `eo_signals` in use case 1. This is the measurement that escalates a
    static susceptibility band into an active corridor warning.
    """
    observed = np.isin(lulc_t1, [WATER_CLASS, FLOODED_VEG_CLASS])
    return min(100.0, _fraction_pct(observed))


def port_metrics(lulc_t0, lulc_t1, coastal_susceptibility, access_exposure):
    """Extract the three use case 3 components for one export terminal.

    `yard_change_pct` is an AREA PROXY for loading activity, not a pile or
    vessel count. `coastal_flood_pct` fuses observed water with the registry's
    coastal susceptibility band, so a dry port in a high-susceptibility zone
    still registers, and an observed flood dominates regardless of band.
    """
    growth = compute_footprint_growth(
        lulc_t0, lulc_t1, PIXEL_AREA_HA, DISTURBANCE_CLASSES)
    yard_change_pct = min(100.0, abs(growth["growth_pct"]))

    observed_water_pct = _fraction_pct(np.isin(lulc_t1, [WATER_CLASS, FLOODED_VEG_CLASS]))
    coastal_flood_pct = min(100.0, max(observed_water_pct,
                                       0.5 * float(coastal_susceptibility)))

    return {
        "yard_change_pct": round(yard_change_pct, 1),
        "coastal_flood_pct": round(coastal_flood_pct, 1),
        "access_exposure": round(float(access_exposure), 1),
    }
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_analyze_metrics.py -q`
Expected: PASS, 14 tests.

- [ ] **Step 6: Smoke-check the analyzer imports without loading a model**

Run: `venv/bin/python -c "from dsi_command_center.pipeline.analyze import CommandCenterAnalyzer; print('ok')"`
Expected: `ok` — `terratorch` is imported lazily inside `_get_model`, so this must not download anything.

- [ ] **Step 7: Commit**

```bash
git add dsi_command_center/core/lulc.py dsi_command_center/pipeline/analyze.py dsi_command_center/tests/test_analyze_metrics.py
git commit -m "feat(dsi-cc): TerraMind analyzer and pure metric extraction"
```

---

### Task 12: Render imagery tiles

**Files:**
- Create: `dsi_command_center/pipeline/render_tiles.py`
- Test: `dsi_command_center/tests/test_render_tiles.py`

**Interfaces:**
- Consumes: `core.lulc.LULC_CLASSES`, `Pillow`, `numpy`.
- Produces:
  - `pipeline.render_tiles.LULC_PALETTE` — dict mapping each of the ten class IDs to an `(r, g, b)` tuple
  - `pipeline.render_tiles.s2_to_rgb(tile, gamma=0.7) -> np.ndarray` (uint8 HxWx3)
  - `pipeline.render_tiles.lulc_to_rgb(lulc) -> np.ndarray` (uint8 HxWx3)
  - `pipeline.render_tiles.sar_to_rgb(sar) -> np.ndarray` (uint8 HxWx3)
  - `pipeline.render_tiles.change_overlay(base_rgb, mask) -> np.ndarray` (uint8 HxWx3)
  - `pipeline.render_tiles.write_png(rgb, output_path, size=512) -> str`
  - `pipeline.render_tiles.render_site_tiles(asset_id, arrays, tiles_dir) -> dict` mapping tile kind (`optical_before`, `optical_after`, `sar`, `change`) to a path relative to `tiles_dir`'s parent, or omitting a kind when its source array is None

- [ ] **Step 1: Write the failing test**

```python
# dsi_command_center/tests/test_render_tiles.py
import os

import numpy as np
import pytest
from PIL import Image

from dsi_command_center.core.lulc import LULC_CLASSES
from dsi_command_center.pipeline.render_tiles import (
    LULC_PALETTE, change_overlay, lulc_to_rgb, render_site_tiles, s2_to_rgb,
    sar_to_rgb, write_png,
)

SIZE = 16


def test_palette_covers_every_lulc_class():
    assert set(LULC_PALETTE) == set(LULC_CLASSES)
    for rgb in LULC_PALETTE.values():
        assert len(rgb) == 3
        assert all(0 <= channel <= 255 for channel in rgb)


def test_s2_to_rgb_produces_a_uint8_image_from_a_12_band_tile():
    tile = np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000
    rgb = s2_to_rgb(tile)
    assert rgb.shape == (SIZE, SIZE, 3)
    assert rgb.dtype == np.uint8


def test_s2_to_rgb_accepts_a_leading_batch_dimension():
    tile = np.random.rand(1, 12, SIZE, SIZE).astype(np.float32) * 3000
    assert s2_to_rgb(tile).shape == (SIZE, SIZE, 3)


def test_s2_to_rgb_on_a_flat_tile_does_not_divide_by_zero():
    """A cloud-blanked or all-zero tile must render, not crash the batch."""
    rgb = s2_to_rgb(np.zeros((12, SIZE, SIZE), dtype=np.float32))
    assert rgb.shape == (SIZE, SIZE, 3)
    assert np.isfinite(rgb).all()


def test_lulc_to_rgb_maps_each_class_to_its_palette_colour():
    lulc = np.zeros((2, 2), dtype=np.int64)
    lulc[0, 0] = 1  # water
    lulc[1, 1] = 8  # bare ground
    rgb = lulc_to_rgb(lulc)

    assert tuple(rgb[0, 0]) == LULC_PALETTE[1]
    assert tuple(rgb[1, 1]) == LULC_PALETTE[8]


def test_sar_to_rgb_produces_a_greyscale_looking_image():
    sar = np.random.rand(2, SIZE, SIZE).astype(np.float32)
    rgb = sar_to_rgb(sar)
    assert rgb.shape == (SIZE, SIZE, 3)
    assert rgb.dtype == np.uint8


def test_change_overlay_tints_only_the_masked_pixels():
    base = np.full((4, 4, 3), 100, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True

    result = change_overlay(base, mask)
    assert tuple(result[0, 0]) != (100, 100, 100)
    assert tuple(result[3, 3]) == (100, 100, 100)


def test_change_overlay_with_an_empty_mask_returns_the_base_unchanged():
    base = np.full((4, 4, 3), 100, dtype=np.uint8)
    result = change_overlay(base, np.zeros((4, 4), dtype=bool))
    np.testing.assert_array_equal(result, base)


def test_write_png_writes_a_square_image_at_the_requested_size(tmp_path):
    path = write_png(np.zeros((SIZE, SIZE, 3), dtype=np.uint8),
                     str(tmp_path / "tile.png"), size=64)
    assert os.path.exists(path)
    with Image.open(path) as img:
        assert img.size == (64, 64)


def test_render_site_tiles_writes_all_four_kinds(tmp_path):
    tiles_dir = tmp_path / "tiles"
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "sar": np.random.rand(2, SIZE, SIZE).astype(np.float32),
        "change_mask": np.zeros((SIZE, SIZE), dtype=bool),
    }
    result = render_site_tiles("kideco_paser", arrays, str(tiles_dir))

    assert set(result) == {"optical_before", "optical_after", "sar", "change"}
    for relative in result.values():
        assert relative.startswith("tiles/")
        assert os.path.exists(tmp_path / relative)


def test_render_site_tiles_omits_kinds_whose_source_is_missing(tmp_path):
    """A site with no SAR scene gets no SAR tile, not a broken image path."""
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": None, "sar": None, "change_mask": None,
    }
    result = render_site_tiles("site_a", arrays, str(tmp_path / "tiles"))
    assert set(result) == {"optical_before"}
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_render_tiles.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.pipeline.render_tiles'`

- [ ] **Step 3: Write `dsi_command_center/pipeline/render_tiles.py`**

```python
"""Render the PNG imagery tiles the wall displays.

Everything the wall shows as a picture is written here, once, at build time.
The wall never renders imagery itself.
"""
import os

import numpy as np
from PIL import Image

from dsi_command_center.core.lulc import LULC_CLASSES

# Carbon-adjacent land-cover palette, legible on a dark wall at distance.
LULC_PALETTE = {
    0: (22, 22, 22),      # No Data
    1: (69, 137, 255),    # Water
    2: (36, 161, 72),     # Trees
    3: (128, 187, 96),    # Grass
    4: (0, 125, 121),     # Flooded Vegetation
    5: (241, 194, 27),    # Crops
    6: (159, 132, 84),    # Scrub/Shrub
    7: (250, 77, 86),     # Built Area
    8: (198, 198, 198),   # Bare Ground
    9: (244, 244, 244),   # Snow/Ice
}

CHANGE_TINT = np.array([250, 77, 86], dtype=np.float32)  # support-error
CHANGE_ALPHA = 0.55

S2_RGB_BAND_INDICES = (3, 2, 1)  # red, green, blue within the 12-band stack


def _drop_batch(data):
    data = np.asarray(data)
    return data[0] if data.ndim == 4 else data


def _normalize(channel):
    """Scale to 0-1 using percentile stretch, tolerating a flat input."""
    low, high = np.percentile(channel, 2), np.percentile(channel, 98)
    if high <= low:
        return np.zeros_like(channel, dtype=np.float32)
    return np.clip((channel - low) / (high - low), 0.0, 1.0)


def s2_to_rgb(tile, gamma=0.7):
    """True-colour composite from a 12-band Sentinel-2 stack."""
    data = _drop_batch(tile).astype(np.float32)
    channels = [_normalize(data[i]) ** gamma for i in S2_RGB_BAND_INDICES]
    return (np.stack(channels, axis=-1) * 255).astype(np.uint8)


def lulc_to_rgb(lulc):
    """Colour a 2D class map with the land-cover palette."""
    classes = np.asarray(lulc).astype(np.int64)
    rgb = np.zeros(classes.shape + (3,), dtype=np.uint8)
    for class_id in LULC_CLASSES:
        rgb[classes == class_id] = LULC_PALETTE[class_id]
    return rgb


def sar_to_rgb(sar):
    """Greyscale composite from a 2-band Sentinel-1 GRD stack."""
    data = _drop_batch(sar).astype(np.float32)
    grey = _normalize(data[0])
    return (np.stack([grey, grey, grey], axis=-1) * 255).astype(np.uint8)


def change_overlay(base_rgb, mask):
    """Tint the changed pixels of `base_rgb` without touching the rest."""
    mask = np.asarray(mask).astype(bool)
    if not mask.any():
        return np.asarray(base_rgb).copy()

    result = np.asarray(base_rgb).astype(np.float32).copy()
    result[mask] = (1 - CHANGE_ALPHA) * result[mask] + CHANGE_ALPHA * CHANGE_TINT
    return result.astype(np.uint8)


def write_png(rgb, output_path, size=512):
    """Write one square PNG, upscaled for a large display."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    image = image.resize((size, size), Image.NEAREST)
    image.save(output_path, format="PNG", optimize=True)
    return output_path


def render_site_tiles(asset_id, arrays, tiles_dir):
    """Write every available tile for one site.

    `arrays` may carry None for any source that could not be fetched or
    classified. Those kinds are omitted from the result, so the wall renders a
    labelled 'imagery unavailable' state rather than a broken image.
    """
    rendered = {}

    def emit(kind, rgb):
        filename = f"{asset_id}_{kind}.png"
        write_png(rgb, os.path.join(tiles_dir, filename))
        rendered[kind] = f"{os.path.basename(tiles_dir)}/{filename}"

    if arrays.get("s2_t0") is not None:
        emit("optical_before", s2_to_rgb(arrays["s2_t0"]))
    if arrays.get("s2_t1") is not None:
        emit("optical_after", s2_to_rgb(arrays["s2_t1"]))
    if arrays.get("sar") is not None:
        emit("sar", sar_to_rgb(arrays["sar"]))
    if arrays.get("change_mask") is not None and arrays.get("s2_t1") is not None:
        emit("change", change_overlay(s2_to_rgb(arrays["s2_t1"]), arrays["change_mask"]))

    return rendered
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_render_tiles.py -q`
Expected: PASS, 11 tests.

- [ ] **Step 5: Commit**

```bash
git add dsi_command_center/pipeline/render_tiles.py dsi_command_center/tests/test_render_tiles.py
git commit -m "feat(dsi-cc): imagery tile rendering"
```

---

### Task 13: The `wall.json` contract and scene assembly

**Files:**
- Create: `dsi_command_center/pipeline/wall_schema.json`
- Create: `dsi_command_center/pipeline/build_scenes.py`
- Test: `dsi_command_center/tests/test_build_scenes.py`

**Interfaces:**
- Consumes: all three use-case payloads, `core.value_at_risk.{aggregate, format_range, DISCLAIMER}`, `jsonschema`.
- Produces:
  - `pipeline.build_scenes.SCENE_IDS = ["overview", "uc1_disaster_corridor", "uc2_landuse_change", "uc3_port_bottleneck"]`
  - `pipeline.build_scenes.build_scene_set(registry, uc1_result, uc2_result, uc3_result, tiles_by_site) -> dict` with keys `headline`, `scenes`
  - `pipeline.build_scenes.build(registry, baseline, tiles_by_site, built_at, variants=()) -> dict`, where `variants` is a sequence of `(Scenario, scene_set)` pairs
  - `pipeline.build_scenes.validate(payload) -> None`, raising `jsonschema.ValidationError`
  - `pipeline.build_scenes.SCHEMA_PATH`

- [ ] **Step 1: Write `dsi_command_center/pipeline/wall_schema.json`**

This is the contract. Writing it first means the assembler is built against a fixed target instead of the schema being back-fitted to whatever the assembler happened to emit.

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "DSI Command Center wall payload",
  "type": "object",
  "required": ["built_at", "registry_hash", "headline", "assumptions",
               "stale_after_hours", "disclaimer", "scenes", "variants"],
  "additionalProperties": false,
  "properties": {
    "built_at": {"type": "string"},
    "registry_hash": {"type": "string", "minLength": 1},
    "active_scenario": {"type": ["string", "null"]},
    "available_scenarios": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["id", "name"],
        "properties": {"id": {"type": "string"}, "name": {"type": "string"},
                       "window": {"type": "string"}}
      }
    },
    "variants": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["scenario_id", "name", "headline", "scenes"],
        "properties": {
          "scenario_id": {"type": "string"},
          "name": {"type": "string"},
          "headline": {"type": "object"},
          "scenes": {"type": "array", "minItems": 4}
        }
      }
    },
    "stale_after_hours": {"type": "number", "exclusiveMinimum": 0},
    "disclaimer": {"type": "string", "minLength": 1},
    "assumptions": {"type": "object"},
    "headline": {
      "type": "object",
      "required": ["total_var_usd", "total_var_label"],
      "properties": {
        "total_var_usd": {"type": "array", "items": {"type": "number"},
                          "minItems": 2, "maxItems": 2},
        "total_var_label": {"type": "string"}
      }
    },
    "scenes": {
      "type": "array",
      "minItems": 4,
      "items": {
        "type": "object",
        "required": ["id", "title", "subtitle", "kpis", "tiles", "alerts",
                     "var_usd", "var_label"],
        "properties": {
          "id": {"type": "string"},
          "title": {"type": "string", "minLength": 1},
          "subtitle": {"type": "string"},
          "kpis": {
            "type": "array",
            "items": {
              "type": "object",
              "required": ["label", "value", "status"],
              "properties": {
                "label": {"type": "string", "minLength": 1},
                "value": {"type": "string", "minLength": 1},
                "status": {"enum": ["high", "medium", "clear", "neutral"]}
              }
            }
          },
          "tiles": {
            "type": "array",
            "items": {
              "type": "object",
              "required": ["site_id", "label", "status", "status_text", "metrics"],
              "properties": {
                "site_id": {"type": "string"},
                "label": {"type": "string", "minLength": 1},
                "status": {"enum": ["high", "medium", "clear"]},
                "status_text": {"type": "string", "minLength": 1},
                "img": {"type": ["string", "null"]},
                "kind": {"type": "string"},
                "headline_metric": {"type": "string"},
                "metrics": {"type": "object"}
              }
            }
          },
          "alerts": {"type": "array", "items": {"type": "string"}},
          "var_usd": {"type": "array", "items": {"type": "number"},
                      "minItems": 2, "maxItems": 2},
          "var_label": {"type": "string"},
          "panels": {
            "type": "array",
            "items": {
              "type": "object",
              "required": ["number", "title", "subtitle", "bullets", "tiles",
                           "var_usd", "var_label"],
              "properties": {
                "number": {"type": "integer", "minimum": 1, "maximum": 3},
                "title": {"type": "string", "minLength": 1},
                "subtitle": {"type": "string"},
                "bullets": {"type": "array", "items": {"type": "string"}},
                "tiles": {"type": "array"},
                "var_usd": {"type": "array", "items": {"type": "number"},
                            "minItems": 2, "maxItems": 2},
                "var_label": {"type": "string"}
              }
            }
          }
        }
      }
    }
  }
}
```

- [ ] **Step 2: Write the failing test**

```python
# dsi_command_center/tests/test_build_scenes.py
import jsonschema
import pytest

from dsi_command_center.core.models import Asset, Registry, Scenario
from dsi_command_center.pipeline import build_scenes

ECONOMICS = {"stale_after_hours": 36, "protection_uplift": [0.15, 0.30]}
BUILT_AT = "2026-07-27T06:00:00+07:00"


def _asset(asset_id, commodity="coal", asset_type="mine"):
    return Asset(id=asset_id, name=asset_id.replace("_", " ").title(),
                 commodity=commodity, asset_type=asset_type, lon=100.0, lat=0.0,
                 throughput_tpd=1000.0, source="test",
                 geometry={"type": "Polygon", "coordinates": [[
                     [99.9, -0.1], [100.1, -0.1], [100.1, 0.1],
                     [99.9, 0.1], [99.9, -0.1]]]})


def _registry():
    scenario = Scenario(id="barito_flood", name="Barito Basin Flood",
                        hazard_type="flood", band="high", window="2026-02",
                        geometry={"type": "Polygon", "coordinates": [[
                            [114.0, -4.0], [116.0, -4.0], [116.0, -2.0],
                            [114.0, -2.0], [114.0, -4.0]]]})
    return Registry(
        assets={a.id: a for a in [_asset("mine_a"), _asset("port_a", asset_type="port")]},
        corridors={}, hazards=[], scenarios={"barito_flood": scenario},
        economics=ECONOMICS, hash="abc123def456")


UC1 = {
    "corridors": [{"id": "c1", "name": "Barito Barge", "commodity": "coal",
                   "score": 82.0, "status": "high", "status_text": "High exposure",
                   "hazard_types": ["flood"], "disruption_days": 5.0,
                   "var_usd": [8e8, 1.5e9], "var_label": "USD 0.8-1.5B"}],
    "assets_in_hazard": 3, "exposure_by_commodity": {},
    "alerts": ["FLOOD - Barito Barge - High exposure - USD 0.8-1.5B"],
    "var_usd": [8e8, 1.5e9], "var_label": "USD 0.8-1.5B", "mean_disruption_days": 5.0,
}
UC2 = {
    "sites": [{"site_id": "mine_a", "name": "Mine A", "commodity": "coal",
               "changed_ha": 412.0, "growth_pct": 22.0, "excursion_pct": 4.0,
               "stress_pct": 2.0, "review_priority": 71.0, "status": "high",
               "status_text": "High exposure", "var_usd": [4e8, 9e8],
               "var_label": "USD 0.4-0.9B"}],
    "total_changed_ha": 412.0, "sites_for_review": 1,
    "var_usd": [4e8, 9e8], "var_label": "USD 0.4-0.9B",
}
UC3 = {
    "ports": [{"site_id": "port_a", "name": "Port A", "commodity": "coal",
               "bottleneck_score": 30.0, "status": "clear", "status_text": "Clear",
               "yard_change_pct": 5.0, "yard_change_note": "Area proxy.",
               "coastal_flood_pct": 10.0, "access_exposure": 0.0,
               "queue_note": "Area proxy.", "days_to_clear": 0.5,
               "var_usd": [6e8, 1.2e9], "var_label": "USD 0.6-1.2B"}],
    "ports_total": 1, "ports_clear": 1,
    "var_usd": [6e8, 1.2e9], "var_label": "USD 0.6-1.2B",
}
TILES = {
    "mine_a": {"optical_before": "tiles/mine_a_optical_before.png",
               "optical_after": "tiles/mine_a_optical_after.png",
               "sar": "tiles/mine_a_sar.png",
               "change": "tiles/mine_a_change.png"},
    "port_a": {"optical_after": "tiles/port_a_optical_after.png"},
}


def _scene_set(registry, tiles_by_site=TILES, uc1_result=UC1):
    return build_scenes.build_scene_set(registry, uc1_result, UC2, UC3, tiles_by_site)


def _build(tiles_by_site=TILES, variants=()):
    registry = _registry()
    return build_scenes.build(
        registry, _scene_set(registry, tiles_by_site), tiles_by_site,
        BUILT_AT, variants=variants)


def test_payload_validates_against_the_schema():
    build_scenes.validate(_build())


def test_all_four_scenes_are_present_and_ordered():
    assert [s["id"] for s in _build()["scenes"]] == build_scenes.SCENE_IDS


def test_headline_total_is_the_sum_of_the_three_use_case_ranges():
    payload = _build()
    assert payload["headline"]["total_var_usd"] == pytest.approx(
        [8e8 + 4e8 + 6e8, 1.5e9 + 9e8 + 1.2e9])


def test_overview_scene_has_exactly_three_numbered_panels():
    overview = _build()["scenes"][0]
    assert overview["id"] == "overview"
    assert [p["number"] for p in overview["panels"]] == [1, 2, 3]
    for panel in overview["panels"]:
        assert panel["bullets"]
        assert panel["var_label"]


def test_every_tile_carries_a_text_status_alongside_its_status():
    for scene in _build()["scenes"]:
        for tile in scene["tiles"]:
            assert tile["status"] in {"high", "medium", "clear"}
            assert tile["status_text"]


def test_a_site_with_no_imagery_gets_a_null_img_not_a_missing_key():
    """The wall renders 'imagery unavailable' from a null, not from a KeyError."""
    payload = _build(tiles_by_site={"mine_a": {}, "port_a": {}})
    tiles = [t for scene in payload["scenes"] for t in scene["tiles"]]
    assert tiles
    assert all(tile["img"] is None for tile in tiles)


def test_disclaimer_and_assumptions_reach_the_wall():
    payload = _build()
    assert payload["disclaimer"] == (
        "Illustrative scenario · not audited actual savings.")
    assert payload["assumptions"] == ECONOMICS
    assert payload["stale_after_hours"] == 36


def test_registry_hash_and_build_time_are_carried_through():
    payload = _build()
    assert payload["registry_hash"] == "abc123def456"
    assert payload["built_at"] == BUILT_AT


def test_available_scenarios_are_listed_for_the_briefing_toggle():
    payload = _build()
    assert payload["available_scenarios"] == [
        {"id": "barito_flood", "name": "Barito Basin Flood", "window": "2026-02"}]
    assert payload["active_scenario"] is None


def test_baseline_ships_with_no_scenario_active_and_no_variants_by_default():
    payload = _build()
    assert payload["active_scenario"] is None
    assert payload["variants"] == []


def test_a_variant_carries_its_own_scenes_and_headline():
    """The wall does no computing, so anything S can show must ship in the file."""
    registry = _registry()
    escalated = dict(UC1, var_usd=[2e9, 4e9], var_label="USD 2.0-4.0B")
    variant_set = build_scenes.build_scene_set(registry, escalated, UC2, UC3, TILES)

    payload = _build(variants=[(registry.scenarios["barito_flood"], variant_set)])

    assert len(payload["variants"]) == 1
    variant = payload["variants"][0]
    assert variant["scenario_id"] == "barito_flood"
    assert variant["name"] == "Barito Basin Flood"
    assert len(variant["scenes"]) == len(build_scenes.SCENE_IDS)
    assert variant["headline"]["total_var_usd"][1] > \
        payload["headline"]["total_var_usd"][1]


def test_variant_scenes_validate_against_the_same_schema_as_the_baseline():
    registry = _registry()
    variant_set = _scene_set(registry)
    payload = _build(variants=[(registry.scenarios["barito_flood"], variant_set)])

    build_scenes.validate(payload)
    assert [s["id"] for s in payload["variants"][0]["scenes"]] == build_scenes.SCENE_IDS


def test_validate_rejects_a_payload_missing_a_required_field():
    payload = _build()
    del payload["headline"]
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)


def test_validate_rejects_an_unknown_status_value():
    payload = _build()
    payload["scenes"][1]["tiles"][0]["status"] = "critical"
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)
```

- [ ] **Step 3: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_build_scenes.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.pipeline.build_scenes'`

- [ ] **Step 4: Write `dsi_command_center/pipeline/build_scenes.py`**

```python
"""Assemble wall.json -- the single interface between pipeline and display.

Every payload is validated against wall_schema.json before it is written, so
the pipeline and the wall app cannot drift apart silently.
"""
import json
import os

import jsonschema

from dsi_command_center.core.value_at_risk import DISCLAIMER, aggregate, format_range

SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wall_schema.json")

SCENE_IDS = ["overview", "uc1_disaster_corridor", "uc2_landuse_change",
             "uc3_port_bottleneck"]

OVERVIEW_BULLETS = {
    1: [
        "Exposure across mines, mills, smelters, roads, rail, barge, and ports",
        "Corridors ranked for CPO, Coal, and Ferro Alloy exports",
        "Supports pre-positioning of inspections and contingency action",
    ],
    2: [
        "Plantations, mine areas, and smelter surroundings monitored remotely",
        "Land-use change, vegetation stress, and flood scars detected",
        "Sites prioritised for field review by elevated change",
    ],
    3: [
        "Coastal flooding, route accessibility, and queue proxies monitored",
        "Disruption around export terminals detected earlier",
        "High-value export corridors prioritised dynamically",
    ],
}


def _load_schema():
    with open(SCHEMA_PATH) as fh:
        return json.load(fh)


def validate(payload):
    """Raise jsonschema.ValidationError if `payload` breaks the contract."""
    jsonschema.validate(instance=payload, schema=_load_schema())


def _tile(site_id, label, status, status_text, tiles_by_site, kind,
          headline_metric, metrics):
    """One imagery tile. A missing image is null, never a missing key."""
    return {
        "site_id": site_id,
        "label": label,
        "status": status,
        "status_text": status_text,
        "kind": kind,
        "img": tiles_by_site.get(site_id, {}).get(kind),
        "headline_metric": headline_metric,
        "metrics": metrics,
    }


def _uc1_tiles(uc1_result, registry, tiles_by_site):
    """Up to eight monitored areas, worst corridors first."""
    corridor_status = {}
    for entry in uc1_result["corridors"]:
        corridor = registry.corridors.get(entry["id"])
        if corridor is None:
            continue
        for asset_id in corridor.asset_ids:
            existing = corridor_status.get(asset_id)
            if existing is None or entry["score"] > existing["score"]:
                corridor_status[asset_id] = entry

    tiles = []
    for asset in registry.assets.values():
        entry = corridor_status.get(asset.id)
        status = entry["status"] if entry else "clear"
        status_text = entry["status_text"] if entry else "Clear"
        headline = entry["var_label"] if entry else "No corridor exposure"
        tiles.append(_tile(
            asset.id, asset.name, status, status_text, tiles_by_site,
            "optical_after", headline,
            {"commodity": asset.commodity, "asset_type": asset.asset_type},
        ))

    order = {"high": 0, "medium": 1, "clear": 2}
    tiles.sort(key=lambda t: order[t["status"]])
    return tiles[:8]


def _uc2_tiles(uc2_result, tiles_by_site):
    """Four kinds per site -- optical before, optical after, SAR, change."""
    tiles = []
    for site in uc2_result["sites"]:
        for kind, label_suffix in (
            ("optical_before", "optical before"),
            ("optical_after", "optical after"),
            ("sar", "SAR"),
            ("change", "changed areas"),
        ):
            tiles.append(_tile(
                site["site_id"], f"{site['name']} - {label_suffix}",
                site["status"], site["status_text"], tiles_by_site, kind,
                f"{site['changed_ha']} ha changed",
                {"review_priority": site["review_priority"],
                 "growth_pct": site["growth_pct"],
                 "excursion_pct": site["excursion_pct"]},
            ))
    return tiles


def _uc3_tiles(uc3_result, tiles_by_site):
    return [
        _tile(port["site_id"], port["name"], port["status"], port["status_text"],
              tiles_by_site, "optical_after",
              f"{port['days_to_clear']} d to clear",
              {"bottleneck_score": port["bottleneck_score"],
               "yard_change_pct": port["yard_change_pct"],
               "yard_change_note": port["yard_change_note"],
               "coastal_flood_pct": port["coastal_flood_pct"],
               "access_exposure": port["access_exposure"],
               "queue_note": port["queue_note"]})
        for port in uc3_result["ports"]
    ]


def _overview_scene(uc1_result, uc2_result, uc3_result, uc1_tiles, uc2_tiles, uc3_tiles):
    panels = [
        {"number": 1, "title": "Disaster Corridor Early Warning",
         "subtitle": "Supply corridor exposure and disruption assessment",
         "bullets": OVERVIEW_BULLETS[1], "tiles": uc1_tiles[:2],
         "var_usd": uc1_result["var_usd"], "var_label": uc1_result["var_label"]},
        {"number": 2, "title": "Land-Use and Operational Change",
         "subtitle": "Environmental footprint and operational change monitoring",
         "bullets": OVERVIEW_BULLETS[2], "tiles": uc2_tiles[:2],
         "var_usd": uc2_result["var_usd"], "var_label": uc2_result["var_label"]},
        {"number": 3, "title": "Port and Export Corridor Bottleneck",
         "subtitle": "Export continuity and logistics resilience",
         "bullets": OVERVIEW_BULLETS[3], "tiles": uc3_tiles[:2],
         "var_usd": uc3_result["var_usd"], "var_label": uc3_result["var_label"]},
    ]
    total = aggregate([uc1_result["var_usd"], uc2_result["var_usd"],
                       uc3_result["var_usd"]])
    return {
        "id": "overview",
        "title": "Danantara Sumber Daya Indonesia - Geospatial Risk Command",
        "subtitle": "Three use cases for CPO, Coal, and Ferro Alloy risk intelligence",
        "kpis": [],
        "tiles": [tile for panel in panels for tile in panel["tiles"]],
        "alerts": uc1_result["alerts"][:2],
        "panels": panels,
        "var_usd": [total[0], total[1]],
        "var_label": format_range(total),
    }


def build_scene_set(registry, uc1_result, uc2_result, uc3_result, tiles_by_site):
    """The four scenes and their combined headline for one scenario state.

    Called once for the baseline and once per scenario variant. Only use case 1
    differs between them -- hazards drive corridor exposure, and nothing else
    reads the hazard layer -- so callers reuse the same uc2/uc3 results.
    """
    uc1_tiles = _uc1_tiles(uc1_result, registry, tiles_by_site)
    uc2_tiles = _uc2_tiles(uc2_result, tiles_by_site)
    uc3_tiles = _uc3_tiles(uc3_result, tiles_by_site)

    total = aggregate([uc1_result["var_usd"], uc2_result["var_usd"],
                       uc3_result["var_usd"]])

    scenes = [
        _overview_scene(uc1_result, uc2_result, uc3_result,
                        uc1_tiles, uc2_tiles, uc3_tiles),
        {
            "id": "uc1_disaster_corridor",
            "title": "Disaster Corridor Early Warning",
            "subtitle": "Supply corridor exposure and disruption assessment",
            "kpis": [
                {"label": "Exposed value", "value": uc1_result["var_label"],
                 "status": "high" if uc1_result["var_usd"][1] > 0 else "clear"},
                {"label": "High-exposure corridors",
                 "value": str(sum(1 for c in uc1_result["corridors"]
                                  if c["status"] == "high")),
                 "status": "high"},
                {"label": "Assets in hazard zone",
                 "value": str(uc1_result["assets_in_hazard"]), "status": "medium"},
                {"label": "Mean disruption estimate",
                 "value": f"{uc1_result['mean_disruption_days']} d", "status": "neutral"},
            ],
            "tiles": uc1_tiles,
            "alerts": uc1_result["alerts"],
            "corridors": uc1_result["corridors"],
            "var_usd": uc1_result["var_usd"],
            "var_label": uc1_result["var_label"],
        },
        {
            "id": "uc2_landuse_change",
            "title": "Land-Use, Environmental Footprint and Operational Change",
            "subtitle": "Optical and SAR change monitoring across monitored sites",
            "kpis": [
                {"label": "Value better protected", "value": uc2_result["var_label"],
                 "status": "medium"},
                {"label": "Area changed",
                 "value": f"{uc2_result['total_changed_ha']} ha", "status": "medium"},
                {"label": "Sites for field review",
                 "value": str(uc2_result["sites_for_review"]), "status": "high"},
                {"label": "Sites monitored",
                 "value": str(len(uc2_result["sites"])), "status": "neutral"},
            ],
            "tiles": uc2_tiles,
            "alerts": [],
            "sites": uc2_result["sites"],
            "var_usd": uc2_result["var_usd"],
            "var_label": uc2_result["var_label"],
        },
        {
            "id": "uc3_port_bottleneck",
            "title": "Port, Coastal and Export Corridor Bottleneck Early Warning",
            "subtitle": "Export continuity and logistics resilience",
            "kpis": [
                {"label": "Value better protected", "value": uc3_result["var_label"],
                 "status": "medium"},
                {"label": "Ports clear",
                 "value": f"{uc3_result['ports_clear']} / {uc3_result['ports_total']}",
                 "status": "clear"},
                {"label": "Ports at risk",
                 "value": str(uc3_result["ports_total"] - uc3_result["ports_clear"]),
                 "status": "high"},
                {"label": "Terminals monitored",
                 "value": str(uc3_result["ports_total"]), "status": "neutral"},
            ],
            "tiles": uc3_tiles,
            "alerts": [],
            "ports": uc3_result["ports"],
            "var_usd": uc3_result["var_usd"],
            "var_label": uc3_result["var_label"],
        },
    ]

    return {
        "headline": {"total_var_usd": [total[0], total[1]],
                     "total_var_label": format_range(total)},
        "scenes": scenes,
    }


def build(registry, baseline, tiles_by_site, built_at, variants=()):
    """Assemble the complete wall payload from a baseline scene set and variants.

    `baseline` and each entry's scene set come from `build_scene_set`. Shipping
    every scenario in one payload is what lets the wall switch between them
    instantly -- it does no computing, so anything it can show must already be
    in the file.
    """
    return {
        "built_at": built_at,
        "registry_hash": registry.hash,
        "active_scenario": None,
        "available_scenarios": [
            {"id": s.id, "name": s.name, "window": s.window}
            for s in registry.scenarios.values()
        ],
        "variants": [
            {"scenario_id": scenario.id, "name": scenario.name,
             "headline": scene_set["headline"], "scenes": scene_set["scenes"]}
            for scenario, scene_set in variants
        ],
        "stale_after_hours": registry.economics.get("stale_after_hours", 36),
        "disclaimer": DISCLAIMER,
        "assumptions": registry.economics,
        "headline": baseline["headline"],
        "scenes": baseline["scenes"],
    }
```

- [ ] **Step 5: Allow the extra scene keys in the schema**

`uc1_disaster_corridor` carries `corridors`, `uc2_landuse_change` carries `sites`, and `uc3_port_bottleneck` carries `ports`. The scene object does not set `additionalProperties: false`, so these pass. Confirm by running the tests.

- [ ] **Step 6: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_build_scenes.py -q`
Expected: PASS, 14 tests.

- [ ] **Step 7: Commit**

```bash
git add dsi_command_center/pipeline/wall_schema.json dsi_command_center/pipeline/build_scenes.py dsi_command_center/tests/test_build_scenes.py
git commit -m "feat(dsi-cc): wall.json schema contract and scene assembly"
```

---

### Task 14: Build CLI with a synthetic mode and a golden-file test

The build has two modes. `--synthetic` generates deterministic rasters with no network and no model, which is how the committed demo artifact is produced reproducibly and how CI exercises the whole pipeline. The default mode fetches real imagery and runs TerraMind.

**Files:**
- Create: `dsi_command_center/pipeline/synthetic.py`
- Create: `dsi_command_center/pipeline/build.py`
- Test: `dsi_command_center/tests/test_build_golden.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `pipeline.synthetic.synthetic_site_arrays(asset_id) -> dict` with keys `s2_t0`, `s2_t1`, `lulc_t0`, `lulc_t1`, `sar`, deterministic for a given `asset_id`
  - `pipeline.build.run(registry_dir, data_dir, out_dir, built_at, synthetic=False, model_size="base", timesteps=6) -> dict` (the validated payload it wrote)
  - `pipeline.build.main(argv=None) -> int` — CLI entrypoint

- [ ] **Step 1: Write the failing test**

```python
# dsi_command_center/tests/test_build_golden.py
import json
import os

import pytest

from dsi_command_center.core.registry import load_registry
from dsi_command_center.pipeline import build, build_scenes, synthetic

REGISTRY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry")
BUILT_AT = "2026-07-27T06:00:00+07:00"


def _run(tmp_path, **overrides):
    kwargs = dict(registry_dir=REGISTRY_DIR, data_dir=str(tmp_path / "data"),
                  out_dir=str(tmp_path / "out"), built_at=BUILT_AT, synthetic=True)
    kwargs.update(overrides)
    return build.run(**kwargs)


def test_synthetic_arrays_are_deterministic_for_a_given_site():
    first = synthetic.synthetic_site_arrays("kideco_paser")
    second = synthetic.synthetic_site_arrays("kideco_paser")
    assert (first["lulc_t1"] == second["lulc_t1"]).all()
    assert (first["s2_t0"] == second["s2_t0"]).all()


def test_synthetic_arrays_differ_between_sites():
    assert not (synthetic.synthetic_site_arrays("kideco_paser")["lulc_t1"]
                == synthetic.synthetic_site_arrays("adaro_tabalong")["lulc_t1"]).all()


def test_synthetic_build_writes_a_valid_wall_json(tmp_path):
    payload = _run(tmp_path)
    build_scenes.validate(payload)

    wall_json = tmp_path / "out" / "wall.json"
    assert wall_json.exists()
    with open(wall_json) as fh:
        assert json.load(fh) == payload


def test_synthetic_build_writes_tiles_for_every_site(tmp_path):
    _run(tmp_path)
    tiles = os.listdir(tmp_path / "out" / "tiles")
    registry = load_registry(REGISTRY_DIR)
    for asset_id in registry.assets:
        assert any(name.startswith(asset_id) for name in tiles), f"no tile for {asset_id}"


def test_every_tile_path_in_the_payload_resolves_to_a_real_file(tmp_path):
    """A null img renders a caveat; a dangling img renders a broken image."""
    payload = _run(tmp_path)
    for scene in payload["scenes"]:
        for tile in scene["tiles"]:
            if tile["img"] is not None:
                assert (tmp_path / "out" / tile["img"]).exists(), tile["img"]


def test_the_build_is_reproducible(tmp_path):
    """Same registry, same built_at, same synthetic seed -> byte-identical output."""
    first = _run(tmp_path / "a")
    second = _run(tmp_path / "b")
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_headline_total_is_positive_and_ordered(tmp_path):
    low, high = _run(tmp_path)["headline"]["total_var_usd"]
    assert 0 < low < high


def test_all_twelve_sites_reach_the_payload(tmp_path):
    payload = _run(tmp_path)
    site_ids = {tile["site_id"] for scene in payload["scenes"] for tile in scene["tiles"]}
    assert set(load_registry(REGISTRY_DIR).assets) == site_ids


def test_every_registry_scenario_ships_as_a_variant(tmp_path):
    payload = _run(tmp_path)
    registry = load_registry(REGISTRY_DIR)

    assert {v["scenario_id"] for v in payload["variants"]} == set(registry.scenarios)
    assert payload["active_scenario"] is None


def test_a_scenario_variant_raises_the_headline_above_baseline(tmp_path):
    """If activating a flood does not move the number, the wall shows nothing."""
    payload = _run(tmp_path)
    baseline_high = payload["headline"]["total_var_usd"][1]

    assert any(v["headline"]["total_var_usd"][1] > baseline_high
               for v in payload["variants"]), \
        "no scenario escalated the headline above baseline"


def test_variant_scenes_reference_the_same_tiles_as_the_baseline(tmp_path):
    """Variants re-score; they must not re-render or drop imagery."""
    payload = _run(tmp_path)
    baseline_imgs = {t["img"] for s in payload["scenes"] for t in s["tiles"]}
    for variant in payload["variants"]:
        variant_imgs = {t["img"] for s in variant["scenes"] for t in s["tiles"]}
        assert variant_imgs == baseline_imgs


def test_cli_runs_end_to_end_in_synthetic_mode(tmp_path):
    exit_code = build.main([
        "--registry-dir", REGISTRY_DIR,
        "--data-dir", str(tmp_path / "data"),
        "--out-dir", str(tmp_path / "out"),
        "--built-at", BUILT_AT,
        "--synthetic",
    ])
    assert exit_code == 0
    assert (tmp_path / "out" / "wall.json").exists()
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_build_golden.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'dsi_command_center.pipeline.synthetic'`

- [ ] **Step 3: Write `dsi_command_center/pipeline/synthetic.py`**

```python
"""Deterministic synthetic rasters, so the whole pipeline can run with no
network, no GPU, and no model download.

This is how the committed demo artifact is produced reproducibly and how CI
exercises the pipeline end to end. The seed is derived from the asset id, so
each site looks different and every site looks the same on every run.
"""
import hashlib

import numpy as np

from dsi_command_center.core.lulc import (
    DISTURBANCE_CLASSES, FLOODED_VEG_CLASS, TREES_CLASS, WATER_CLASS,
)

TILE_SIZE = 224
BAND_COUNT = 12


def _seed_for(asset_id):
    return int(hashlib.sha256(asset_id.encode("utf-8")).hexdigest()[:8], 16)


def synthetic_site_arrays(asset_id):
    """Build a plausible, deterministic before/after pair for one site."""
    rng = np.random.RandomState(_seed_for(asset_id))

    lulc_t0 = np.full((TILE_SIZE, TILE_SIZE), TREES_CLASS, dtype=np.int64)
    lulc_t0[:40, :] = WATER_CLASS
    lulc_t0[rng.rand(TILE_SIZE, TILE_SIZE) < 0.12] = 5  # scattered crops

    lulc_t1 = lulc_t0.copy()

    # A rectangular clearing whose size and position vary by site.
    height = 20 + rng.randint(0, 70)
    width = 20 + rng.randint(0, 70)
    top = 40 + rng.randint(0, TILE_SIZE - height - 40)
    left = rng.randint(0, TILE_SIZE - width)
    lulc_t1[top:top + height, left:left + width] = sorted(DISTURBANCE_CLASSES)[-1]

    # Occasional flooding, deterministic per site.
    if rng.rand() < 0.4:
        flood_height = 10 + rng.randint(0, 30)
        lulc_t1[40:40 + flood_height, :] = FLOODED_VEG_CLASS

    s2_t0 = rng.rand(BAND_COUNT, TILE_SIZE, TILE_SIZE).astype(np.float32) * 3000
    s2_t1 = rng.rand(BAND_COUNT, TILE_SIZE, TILE_SIZE).astype(np.float32) * 3000
    sar = rng.rand(2, TILE_SIZE, TILE_SIZE).astype(np.float32)

    return {"s2_t0": s2_t0, "s2_t1": s2_t1, "lulc_t0": lulc_t0,
            "lulc_t1": lulc_t1, "sar": sar}
```

- [ ] **Step 4: Write `dsi_command_center/pipeline/build.py`**

```python
#!/usr/bin/env python3
"""Build the wall artifact.

    venv/bin/python -m dsi_command_center.pipeline.build --synthetic
    venv/bin/python -m dsi_command_center.pipeline.build --model-size base --timesteps 6

Synthetic mode needs no network, no GPU, and no model download. Default mode
fetches Sentinel-2 and Sentinel-1 imagery and runs TerraMind, which takes
minutes to hours depending on the device.
"""
import argparse
import json
import os
import sys

import numpy as np

from dsi_command_center.core.registry import load_registry
from dsi_command_center.pipeline import build_scenes, fetch_imagery, render_tiles
from dsi_command_center.pipeline.analyze import (
    eo_signal_for_site, port_metrics, site_change_metrics,
)
from dsi_command_center.pipeline.synthetic import synthetic_site_arrays
from dsi_command_center.usecases import uc1_disaster_corridor as uc1
from dsi_command_center.usecases import uc2_landuse_change as uc2
from dsi_command_center.usecases import uc3_port_bottleneck as uc3

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REGISTRY_DIR = os.path.join(PACKAGE_ROOT, "registry")
DEFAULT_OUT_DIR = os.path.join(PACKAGE_ROOT, "wall", "data")
DEFAULT_DATA_DIR = os.path.join(
    os.path.dirname(PACKAGE_ROOT), "demo_data", "dsi_command_center")


def _load_real_arrays(asset, paths, analyzer):
    """Load the fetched tiles for one asset and classify them with TerraMind."""
    import rasterio
    import torch

    def read(path):
        if path is None or not os.path.exists(path):
            return None
        with rasterio.open(path) as src:
            return src.read().astype(np.float32)

    s2_t0, s2_t1, sar = read(paths["t0"]), read(paths["t1"]), read(paths["sar"])
    if s2_t0 is None or s2_t1 is None:
        print(f"  {asset.id}: imagery unavailable, skipping inference")
        return {"s2_t0": s2_t0, "s2_t1": s2_t1, "sar": sar,
                "lulc_t0": None, "lulc_t1": None}

    lulc_t0, lulc_t1 = analyzer.classify_pair(
        torch.tensor(s2_t0).unsqueeze(0), torch.tensor(s2_t1).unsqueeze(0))
    return {"s2_t0": s2_t0, "s2_t1": s2_t1, "sar": sar,
            "lulc_t0": lulc_t0, "lulc_t1": lulc_t1}


# Registry AOIs are 2.4 km squares matched to the tile footprint, so no change
# can fall outside one. Passing None rather than an all-True mask keeps that
# honest: the scorer reports no excursion claim rather than a computed zero.
# Supply real concession polygons here to make the metric meaningful.
BOUNDARY_MASK = None


def run(registry_dir, data_dir, out_dir, built_at, synthetic=False,
        model_size="base", timesteps=6):
    """Run the whole pipeline and write wall.json plus tiles into `out_dir`."""
    registry = load_registry(registry_dir)
    print(f"[build] registry {registry.hash} - {len(registry.assets)} assets, "
          f"{len(registry.corridors)} corridors")

    analyzer = None
    fetched = {}
    if not synthetic:
        from dsi_command_center.pipeline.analyze import CommandCenterAnalyzer

        fetched = fetch_imagery.fetch_all(registry, data_dir)
        analyzer = CommandCenterAnalyzer(model_size=model_size, timesteps=timesteps)

    tiles_dir = os.path.join(out_dir, "tiles")
    tiles_by_site = {}
    eo_signals_by_asset = {}
    uc2_entries = []
    uc3_entries = []

    for asset in registry.assets.values():
        if synthetic:
            arrays = synthetic_site_arrays(asset.id)
        else:
            arrays = _load_real_arrays(asset, fetched[asset.id], analyzer)

        lulc_t0, lulc_t1 = arrays.get("lulc_t0"), arrays.get("lulc_t1")
        change_mask = None

        if lulc_t0 is not None and lulc_t1 is not None:
            metrics = site_change_metrics(lulc_t0, lulc_t1, BOUNDARY_MASK)
            change_mask = metrics["new_disturbance_mask"]
            eo_signals_by_asset[asset.id] = eo_signal_for_site(lulc_t1)

            if asset.asset_type == "port":
                uc3_entries.append(uc3.score_port(
                    asset,
                    port_metrics(lulc_t0, lulc_t1,
                                 coastal_susceptibility=55.0, access_exposure=0.0),
                    registry.economics))
            else:
                uc2_entries.append(uc2.score_site(asset, metrics, registry.economics))

        tiles_by_site[asset.id] = render_tiles.render_site_tiles(
            asset.id,
            {"s2_t0": arrays.get("s2_t0"), "s2_t1": arrays.get("s2_t1"),
             "sar": arrays.get("sar"), "change_mask": change_mask},
            tiles_dir)

    # A corridor inherits the strongest observed signal among its assets.
    eo_signals = {}
    for corridor in registry.corridors.values():
        signals = [eo_signals_by_asset.get(a, 0.0) for a in corridor.asset_ids]
        eo_signals[corridor.id] = max(signals) if signals else 0.0

    uc2_result = uc2.score(uc2_entries)
    uc3_result = uc3.score(uc3_entries)

    def scene_set_for(scenario_ids):
        return build_scenes.build_scene_set(
            registry, uc1.score(registry, eo_signals, scenario_ids),
            uc2_result, uc3_result, tiles_by_site)

    # Every scenario ships in the payload so the wall can switch between them
    # instantly. Only use case 1 reads the hazard layer, so a variant costs one
    # cheap re-score -- the expensive TerraMind pass above is shared by all.
    baseline = scene_set_for(())
    variants = [(scenario, scene_set_for([scenario.id]))
                for scenario in registry.scenarios.values()]
    print(f"[build] {len(variants)} scenario variant(s) included")

    payload = build_scenes.build(registry, baseline, tiles_by_site,
                                 built_at, variants=variants)
    build_scenes.validate(payload)

    os.makedirs(out_dir, exist_ok=True)
    wall_json = os.path.join(out_dir, "wall.json")
    with open(wall_json, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
        fh.write("\n")

    print(f"[build] wrote {wall_json}")
    print(f"[build] headline {payload['headline']['total_var_label']}")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the DSI command center wall artifact")
    parser.add_argument("--registry-dir", default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--built-at", required=True,
                        help="ISO 8601 build timestamp, e.g. 2026-07-27T06:00:00+07:00")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use deterministic synthetic rasters; no network or model")
    parser.add_argument("--model-size", default="base",
                        choices=["tiny", "small", "base", "large"])
    parser.add_argument("--timesteps", type=int, default=6)
    args = parser.parse_args(argv)
    run(args.registry_dir, args.data_dir, args.out_dir, args.built_at,
        synthetic=args.synthetic, model_size=args.model_size,
        timesteps=args.timesteps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_build_golden.py -q`
Expected: PASS, 12 tests.

- [ ] **Step 6: Generate the committed demo artifact**

```bash
venv/bin/python -m dsi_command_center.pipeline.build --synthetic --built-at "2026-07-27T06:00:00+07:00"
```

Expected: `[build] wrote .../dsi_command_center/wall/data/wall.json` and a headline line reading `USD` followed by a range.

- [ ] **Step 7: Run the whole suite**

Run: `venv/bin/python -m pytest geo_core dsi_command_center -q`
Expected: PASS, no failures.

- [ ] **Step 8: Commit**

```bash
git add dsi_command_center/pipeline dsi_command_center/tests/test_build_golden.py dsi_command_center/wall/data
git commit -m "feat(dsi-cc): build CLI with synthetic mode and reproducibility tests"
```

---

## Sprint 5 — The wall app

Vanilla HTML, CSS, and JavaScript. No framework, no build step, no external requests. Open `index.html` from any static server and it works.

Apply the `ui-design-pro` skill while implementing these four tasks.

### Task 15: Locator data, design tokens, and the static shell

**Files:**
- Modify: `dsi_command_center/pipeline/build_scenes.py` (add a `locator` block per scene)
- Modify: `dsi_command_center/pipeline/wall_schema.json` (allow it)
- Create: `dsi_command_center/wall/tokens.css`
- Create: `dsi_command_center/wall/index.html`
- Test: `dsi_command_center/tests/test_build_scenes.py` (extend)

**Interfaces:**
- Produces: every scene gains `locator: {bounds: [minLon, minLat, maxLon, maxLat], points: [{site_id, lon, lat, status}]}`. CSS custom properties on `:root`: `--ui-background`, `--ui-01`, `--ui-03`, `--text-01`, `--text-02`, `--text-helper`, `--interactive`, `--support-error`, `--support-warning`, `--support-success`, and the type scale `--fs-headline`, `--fs-kpi`, `--fs-panel`, `--fs-body`, `--fs-tile`. DOM ids consumed by `app.js`: `#wall`, `#scene-title`, `#scene-subtitle`, `#built-at`, `#stale-chip`, `#scene-body`, `#filmstrip`, `#ticker`, `#lightbox`, `#assumptions`, `#setup-error`.

- [ ] **Step 1: Write the failing test — append to `dsi_command_center/tests/test_build_scenes.py`**

```python
def test_every_scene_carries_a_locator_with_bounds_and_points():
    for scene in _build()["scenes"]:
        locator = scene["locator"]
        assert len(locator["bounds"]) == 4
        min_lon, min_lat, max_lon, max_lat = locator["bounds"]
        assert min_lon < max_lon and min_lat < max_lat
        for point in locator["points"]:
            assert min_lon <= point["lon"] <= max_lon
            assert min_lat <= point["lat"] <= max_lat
            assert point["status"] in {"high", "medium", "clear"}


def test_locator_bounds_span_indonesia_even_for_a_single_clustered_scene():
    """A locator that auto-zooms to two adjacent sites is unreadable."""
    min_lon, min_lat, max_lon, max_lat = _build()["scenes"][1]["locator"]["bounds"]
    assert min_lon <= 95.0 and max_lon >= 141.0
    assert min_lat <= -11.0 and max_lat >= 6.0


def test_locator_point_status_matches_the_tile_status_for_that_site():
    scene = _build()["scenes"][1]
    tile_status = {t["site_id"]: t["status"] for t in scene["tiles"]}
    for point in scene["locator"]["points"]:
        assert point["status"] == tile_status[point["site_id"]]
```

- [ ] **Step 2: Run it to verify it fails**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_build_scenes.py -q`
Expected: FAIL with `KeyError: 'locator'`

- [ ] **Step 3: Add the locator builder to `dsi_command_center/pipeline/build_scenes.py`**

Insert near the other helpers:

```python
# Fixed national bounds. Auto-fitting to whichever sites a scene happens to
# show would zoom a two-site scene down to a meaningless patch of ocean, and
# the viewer loses all sense of where in Indonesia they are looking.
INDONESIA_BOUNDS = [94.0, -11.5, 141.5, 6.5]


def _locator(tiles, registry):
    """Locator points for whichever sites this scene shows, deduplicated."""
    seen = {}
    for tile in tiles:
        asset = registry.assets.get(tile["site_id"])
        if asset is None or tile["site_id"] in seen:
            continue
        seen[tile["site_id"]] = {
            "site_id": asset.id, "lon": asset.lon, "lat": asset.lat,
            "status": tile["status"],
        }
    return {"bounds": list(INDONESIA_BOUNDS), "points": list(seen.values())}
```

Then add `"locator": _locator(<that scene's tiles>, registry)` to each of the four scene dicts. `_overview_scene` needs `registry` passed in — add it as a parameter and update the call site in `build`.

- [ ] **Step 4: Allow it in the schema**

In `wall_schema.json`, add to the scene object's `properties`:

```json
"locator": {
  "type": "object",
  "required": ["bounds", "points"],
  "properties": {
    "bounds": {"type": "array", "items": {"type": "number"},
               "minItems": 4, "maxItems": 4},
    "points": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["site_id", "lon", "lat", "status"],
        "properties": {
          "site_id": {"type": "string"},
          "lon": {"type": "number"}, "lat": {"type": "number"},
          "status": {"enum": ["high", "medium", "clear"]}
        }
      }
    }
  }
}
```

Add `"locator"` to the scene's `required` array.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `venv/bin/python -m pytest dsi_command_center/tests/test_build_scenes.py -q`
Expected: PASS, 17 tests.

- [ ] **Step 6: Write `dsi_command_center/wall/tokens.css`**

```css
/* IBM Carbon Gray-100 dark theme tokens.
   These are the DARK-theme variants, deliberately different from the
   light-theme values in dsi_demo/theme.py. A wall that is on all day must
   not be a white rectangle.

   The type scale is expressed in rem against a root font-size set in vw, so
   the entire wall scales from 1920x1080 to 3840x2160 without a media query.
   The floor is 20px at 1920 width -- nothing on the wall goes below it. */

:root {
  --ui-background: #161616;
  --ui-01: #262626;
  --ui-02: #1c1c1c;
  --ui-03: #393939;
  --text-01: #f4f4f4;
  --text-02: #c6c6c6;
  --text-helper: #8d8d8d;
  --interactive: #4589ff;
  --support-error: #fa4d56;
  --support-warning: #f1c21b;
  --support-success: #42be65;

  --status-high: var(--support-error);
  --status-medium: var(--support-warning);
  --status-clear: var(--support-success);

  /* 1rem = 16px at 1920px viewport width, and scales with the display. */
  font-size: 0.8333vw;

  --fs-headline: 5.5rem;  /* 88px at 1920 */
  --fs-kpi: 4rem;         /* 64px */
  --fs-panel: 1.75rem;    /* 28px */
  --fs-body: 1.25rem;     /* 20px -- the floor */
  --fs-tile: 1rem;        /* 16px, tile labels only */

  --space-1: 0.5rem;
  --space-2: 1rem;
  --space-3: 1.5rem;
  --space-4: 2rem;

  --transition-scene: 400ms;
}

/* Below 1200px the vw-based root would drop the body text under its floor.
   Pin it so a laptop preview stays legible while authoring. */
@media (max-width: 1200px) {
  :root { font-size: 10px; }
}

@media (prefers-reduced-motion: reduce) {
  :root { --transition-scene: 0ms; }
}
```

- [ ] **Step 7: Write `dsi_command_center/wall/index.html`**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DSI Geospatial Risk Command</title>
  <link rel="stylesheet" href="tokens.css">
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <div id="setup-error" class="setup-error" hidden>
    <h1>No wall data found</h1>
    <p>The wall renders <code>data/wall.json</code>, which has not been built yet.</p>
    <p>Run the build, then reload this page:</p>
    <pre>python -m dsi_command_center.pipeline.build --synthetic --built-at "$(date -Iseconds)"</pre>
  </div>

  <main id="wall" class="wall" hidden>
    <header class="wall-header">
      <div class="wall-header__titles">
        <h1 id="scene-title" class="wall-header__title"></h1>
        <p id="scene-subtitle" class="wall-header__subtitle"></p>
      </div>
      <div class="wall-header__meta">
        <span id="stale-chip" class="chip chip--stale" hidden>DATA STALE</span>
        <span id="scenario-chip" class="chip chip--scenario" hidden></span>
        <span id="built-at" class="wall-header__built"></span>
        <span id="mode-chip" class="chip"></span>
      </div>
    </header>

    <section id="scene-body" class="scene-body"></section>

    <div id="ticker" class="ticker" hidden></div>

    <nav id="filmstrip" class="filmstrip"></nav>

    <p class="disclaimer" id="disclaimer"></p>
  </main>

  <div id="lightbox" class="lightbox" hidden>
    <button class="lightbox__close" data-close aria-label="Close">Close</button>
    <figure class="lightbox__figure">
      <img id="lightbox-img" alt="">
      <figcaption id="lightbox-caption"></figcaption>
    </figure>
  </div>

  <aside id="assumptions" class="assumptions" hidden>
    <button class="assumptions__close" data-close aria-label="Close">Close</button>
    <h2>Assumptions</h2>
    <p class="assumptions__lede">
      Every figure on this wall is computed from the values below. Nothing here
      is audited.
    </p>
    <pre id="assumptions-body"></pre>
  </aside>

  <script src="app.js"></script>
</body>
</html>
```

- [ ] **Step 8: Commit**

```bash
git add dsi_command_center/pipeline dsi_command_center/wall dsi_command_center/tests/test_build_scenes.py
git commit -m "feat(dsi-cc): locator data, Carbon dark tokens, and wall shell"
```

---

### Task 16: The scene engine

**Files:**
- Create: `dsi_command_center/wall/app.js`
- Create: `.claude/launch.json`

**Interfaces:**
- Consumes: `data/wall.json`, the DOM ids from Task 15.
- Produces: `window.wallApp` exposing `{ state, goTo(index), next(), setMode(mode), toggleAssumptions(), openLightbox(tile), closeOverlays(), togglePaused(), cycleScenario() }` for verification from the browser console. `state.variantIndex` is 0 for baseline and 1..n for `data.variants[i-1]`. Renderers are supplied by Task 17 via `window.wallRenderers = { overview, useCase }`.

- [ ] **Step 1: Write `dsi_command_center/wall/app.js`**

```javascript
/* DSI Geospatial Risk Command -- scene engine.
 *
 * Loads data/wall.json once and renders it. No computation, no network after
 * the initial load, and no spinner anywhere: by the time this file runs, all
 * the slow work has already happened in the Python build.
 *
 * Two modes share one scene list:
 *   wall      -- unattended, auto-advances, no cursor, no chrome
 *   briefing  -- presenter-driven, timer paused, keyboard and clicks live
 */
(function () {
  'use strict';

  var ADVANCE_MS = 45000;
  var CURSOR_IDLE_MS = 3000;
  var BURN_IN_MS = 15 * 60 * 1000;
  var BURN_IN_STEPS = [0, 1, 0, -1];

  var state = {
    data: null,
    sceneIndex: 0,
    variantIndex: 0,
    mode: 'wall',
    paused: false,
    timer: null,
    cursorTimer: null,
    burnInIndex: 0
  };

  function $(id) { return document.getElementById(id); }

  function modeFromUrl() {
    var match = /[?&]mode=(wall|briefing)/.exec(window.location.search);
    return match ? match[1] : 'wall';
  }

  function hoursSince(isoString) {
    var then = Date.parse(isoString);
    if (isNaN(then)) { return Infinity; }
    return (Date.now() - then) / 3600000;
  }

  function formatBuiltAt(isoString) {
    var parsed = new Date(isoString);
    if (isNaN(parsed.getTime())) { return isoString; }
    return parsed.toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
  }

  function renderHeader() {
    var scene = activeSceneSet()[state.sceneIndex];
    $('scene-title').textContent = scene.title;
    $('scene-subtitle').textContent = scene.subtitle;
    $('built-at').textContent = 'Built ' + formatBuiltAt(state.data.built_at) +
      ' - registry ' + state.data.registry_hash;

    var stale = hoursSince(state.data.built_at) > state.data.stale_after_hours;
    $('stale-chip').hidden = !stale;

    var scenarioChip = $('scenario-chip');
    var scenarioName = activeScenarioName();
    scenarioChip.textContent = scenarioName ? 'SCENARIO: ' + scenarioName : '';
    scenarioChip.hidden = !scenarioName;

    $('mode-chip').textContent = state.mode === 'wall' ? 'OPS WALL' : 'BRIEFING';
    $('disclaimer').textContent = state.data.disclaimer;
  }

  function renderTicker() {
    var scene = activeSceneSet()[state.sceneIndex];
    var ticker = $('ticker');
    var alerts = scene.alerts || [];

    if (!alerts.length) {
      ticker.hidden = true;
      ticker.textContent = '';
      return;
    }
    ticker.hidden = false;
    ticker.textContent = alerts.join('     |     ');
  }

  function renderFilmstrip() {
    var strip = $('filmstrip');
    strip.textContent = '';

    activeSceneSet().forEach(function (scene, index) {
      var button = document.createElement('button');
      button.className = 'filmstrip__item' +
        (index === state.sceneIndex ? ' filmstrip__item--active' : '');
      button.type = 'button';
      button.textContent = scene.title;
      button.addEventListener('click', function () { goTo(index); });

      if (index === state.sceneIndex && state.mode === 'wall' && !state.paused) {
        var progress = document.createElement('span');
        progress.className = 'filmstrip__progress';
        progress.style.animationDuration = ADVANCE_MS + 'ms';
        button.appendChild(progress);
      }
      strip.appendChild(button);
    });
  }

  function renderScene() {
    var scene = activeSceneSet()[state.sceneIndex];
    var body = $('scene-body');
    var renderers = window.wallRenderers || {};
    // Renderers read data.headline for the overview total band, which differs
    // per scenario, so hand them the active variant's headline.
    var data = Object.assign({}, state.data, { headline: activeHeadline() });

    body.classList.remove('scene-body--entering');
    body.textContent = '';

    var rendered = scene.id === 'overview'
      ? renderers.overview(scene, data)
      : renderers.useCase(scene, data);
    body.appendChild(rendered);

    // Force a reflow so the entry transition replays on every scene change.
    void body.offsetWidth;
    body.classList.add('scene-body--entering');

    renderHeader();
    renderTicker();
    renderFilmstrip();
  }

  function goTo(index) {
    var count = activeSceneSet().length;
    state.sceneIndex = ((index % count) + count) % count;
    renderScene();
    restartTimer();
  }

  function next() { goTo(state.sceneIndex + 1); }

  function restartTimer() {
    if (state.timer) { window.clearTimeout(state.timer); state.timer = null; }
    if (state.mode === 'wall' && !state.paused) {
      state.timer = window.setTimeout(next, ADVANCE_MS);
    }
  }

  function togglePaused() {
    state.paused = !state.paused;
    restartTimer();
    renderFilmstrip();
  }

  function setMode(mode) {
    state.mode = mode === 'briefing' ? 'briefing' : 'wall';
    document.body.classList.toggle('is-wall-mode', state.mode === 'wall');
    renderHeader();
    renderFilmstrip();
    restartTimer();
    resetCursor();
  }

  function resetCursor() {
    document.body.classList.remove('is-cursor-hidden');
    if (state.cursorTimer) { window.clearTimeout(state.cursorTimer); }
    if (state.mode !== 'wall') { return; }
    state.cursorTimer = window.setTimeout(function () {
      document.body.classList.add('is-cursor-hidden');
    }, CURSOR_IDLE_MS);
  }

  function closeOverlays() {
    $('lightbox').hidden = true;
    $('assumptions').hidden = true;
  }

  function openLightbox(tile) {
    if (!tile || !tile.img) { return; }
    $('lightbox-img').src = tile.img;
    $('lightbox-img').alt = tile.label;
    $('lightbox-caption').textContent =
      tile.label + ' - ' + tile.status_text + ' - ' + (tile.headline_metric || '');
    $('lightbox').hidden = false;
  }

  function toggleAssumptions() {
    var panel = $('assumptions');
    if (panel.hidden) {
      $('assumptions-body').textContent =
        JSON.stringify(state.data.assumptions, null, 2);
      panel.hidden = false;
    } else {
      panel.hidden = true;
    }
  }

  /* Every scenario ships precomputed in wall.json, so switching is a swap of
     which scene set is live -- no recompute, no fetch, no delay. Index 0 is
     the baseline; 1..n are the variants in registry order. */
  function scenarioStates() {
    return [null].concat(state.data.variants || []);
  }

  function activeSceneSet() {
    var variant = scenarioStates()[state.variantIndex];
    return variant ? variant.scenes : state.data.scenes;
  }

  function activeHeadline() {
    var variant = scenarioStates()[state.variantIndex];
    return variant ? variant.headline : state.data.headline;
  }

  function activeScenarioName() {
    var variant = scenarioStates()[state.variantIndex];
    return variant ? variant.name : null;
  }

  function cycleScenario() {
    var count = scenarioStates().length;
    if (count < 2) { return; }
    state.variantIndex = (state.variantIndex + 1) % count;
    renderScene();
  }

  function onKeyDown(event) {
    var key = event.key;
    if (key === 'Escape') { closeOverlays(); return; }
    if (key === '0') { goTo(0); return; }
    if (key === '1' || key === '2' || key === '3') { goTo(parseInt(key, 10)); return; }
    if (key === ' ') {
      // Pause/resume without changing mode: a presenter who hits Space in
      // briefing mode wants the timer held, not the wall handed back to itself.
      event.preventDefault();
      togglePaused();
      return;
    }
    if (key === 'm' || key === 'M') {
      setMode(state.mode === 'wall' ? 'briefing' : 'wall'); return;
    }
    if (key === 'a' || key === 'A') { toggleAssumptions(); return; }
    if (key === 'f' || key === 'F') {
      if (document.fullscreenElement) { document.exitFullscreen(); }
      else if (document.documentElement.requestFullscreen) {
        document.documentElement.requestFullscreen();
      }
      return;
    }
    if (key === 's' || key === 'S') { cycleScenario(); }
  }

  function startBurnInShift() {
    // An always-on display will retain a static layout. A one-pixel shift on a
    // slow cycle is invisible to a viewer and enough to prevent it.
    window.setInterval(function () {
      state.burnInIndex = (state.burnInIndex + 1) % BURN_IN_STEPS.length;
      var offset = BURN_IN_STEPS[state.burnInIndex];
      $('wall').style.transform = 'translate(' + offset + 'px, ' + offset + 'px)';
    }, BURN_IN_MS);
  }

  function showSetupError() {
    $('setup-error').hidden = false;
    $('wall').hidden = true;
  }

  function start(data) {
    state.data = data;
    $('wall').hidden = false;
    $('setup-error').hidden = true;

    setMode(modeFromUrl());
    goTo(0);
    startBurnInShift();

    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('mousemove', resetCursor);
    Array.prototype.forEach.call(document.querySelectorAll('[data-close]'),
      function (button) { button.addEventListener('click', closeOverlays); });
  }

  window.wallApp = {
    state: state, goTo: goTo, next: next, setMode: setMode,
    toggleAssumptions: toggleAssumptions, openLightbox: openLightbox,
    closeOverlays: closeOverlays, togglePaused: togglePaused,
    cycleScenario: cycleScenario
  };

  window.addEventListener('DOMContentLoaded', function () {
    fetch('data/wall.json', { cache: 'no-store' })
      .then(function (response) {
        if (!response.ok) { throw new Error('HTTP ' + response.status); }
        return response.json();
      })
      .then(start)
      .catch(function (error) {
        window.console.error('wall.json could not be loaded:', error);
        showSetupError();
      });
  });
}());
```

- [ ] **Step 2: Write `.claude/launch.json`**

```json
{
  "version": "0.0.1",
  "configurations": [
    {
      "name": "dsi-command-center-wall",
      "runtimeExecutable": "python3",
      "runtimeArgs": ["-m", "http.server", "8777",
                      "--directory", "dsi_command_center/wall"],
      "port": 8777
    }
  ]
}
```

If `.claude/launch.json` already exists, add this configuration to its `configurations` array rather than overwriting the file.

- [ ] **Step 3: Commit**

```bash
git add dsi_command_center/wall/app.js .claude/launch.json
git commit -m "feat(dsi-cc): wall scene engine with ops and briefing modes"
```

---

### Task 17: Scene renderers — imagery-first tile wall and reference triptych

Design direction D+: in every use-case scene the satellite tile wall is the dominant element and the map is demoted to a small locator. The overview scene mirrors the source infographic panel for panel.

**Files:**
- Create: `dsi_command_center/wall/renderers.js`
- Modify: `dsi_command_center/wall/index.html` (load `renderers.js` before `app.js`)

**Interfaces:**
- Consumes: a scene object and the full payload.
- Produces: `window.wallRenderers = { overview(scene, data) -> HTMLElement, useCase(scene, data) -> HTMLElement }`, plus `window.wallRenderers.locatorSvg(locator) -> SVGElement` and `window.wallRenderers.tileEl(tile) -> HTMLElement` for reuse and console verification.

- [ ] **Step 1: Write `dsi_command_center/wall/renderers.js`**

```javascript
/* Scene renderers for the DSI wall.
 *
 * Direction D+ -- imagery first. In every use-case scene the satellite tile
 * wall is the dominant element and the map is a small locator, not a basemap.
 * The overview scene is the source infographic, alive: same three numbered
 * panels, same value-at-risk footers, same total band.
 *
 * Every status indicator renders a colour AND a text label. Never one alone.
 */
(function () {
  'use strict';

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (text !== undefined && text !== null) { node.textContent = text; }
    return node;
  }

  function svgEl(tag, attributes) {
    var node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.keys(attributes || {}).forEach(function (name) {
      node.setAttribute(name, attributes[name]);
    });
    return node;
  }

  /* A deliberately abstract locator: a graticule and status-coloured points
     over fixed national bounds. Not a basemap -- D+ demoted the map, and an
     honest abstract locator beats a fake coastline. */
  function locatorSvg(locator) {
    var width = 100;
    var height = 60;
    var bounds = locator.bounds;
    var svg = svgEl('svg', {
      viewBox: '0 0 ' + width + ' ' + height,
      class: 'locator', preserveAspectRatio: 'xMidYMid meet',
      role: 'img', 'aria-label': 'Locator map of monitored sites in Indonesia'
    });

    for (var gx = 0; gx <= width; gx += 10) {
      svg.appendChild(svgEl('line', {
        x1: gx, y1: 0, x2: gx, y2: height, class: 'locator__grid' }));
    }
    for (var gy = 0; gy <= height; gy += 10) {
      svg.appendChild(svgEl('line', {
        x1: 0, y1: gy, x2: width, y2: gy, class: 'locator__grid' }));
    }

    locator.points.forEach(function (point) {
      var x = (point.lon - bounds[0]) / (bounds[2] - bounds[0]) * width;
      var y = height - (point.lat - bounds[1]) / (bounds[3] - bounds[1]) * height;
      svg.appendChild(svgEl('circle', {
        cx: x.toFixed(2), cy: y.toFixed(2), r: point.status === 'clear' ? 1.1 : 1.6,
        class: 'locator__point locator__point--' + point.status
      }));
    });

    return svg;
  }

  function statusDot(status, statusText) {
    var wrap = el('span', 'status');
    wrap.appendChild(el('span', 'status__dot status__dot--' + status));
    wrap.appendChild(el('span', 'status__text', statusText));
    return wrap;
  }

  function tileEl(tile) {
    var figure = el('figure', 'tile tile--' + tile.status);
    figure.setAttribute('tabindex', '0');
    figure.setAttribute('role', 'button');
    figure.setAttribute('aria-label', tile.label + ', ' + tile.status_text);

    if (tile.img) {
      var img = el('img', 'tile__img');
      img.src = tile.img;
      img.alt = tile.label;
      img.loading = 'eager';
      figure.appendChild(img);
    } else {
      var placeholder = el('div', 'tile__unavailable');
      placeholder.appendChild(el('span', null, 'Imagery unavailable'));
      placeholder.appendChild(el('span', 'tile__unavailable-note',
        'No usable scene for this site in the build window'));
      figure.appendChild(placeholder);
    }

    var caption = el('figcaption', 'tile__caption');
    caption.appendChild(el('span', 'tile__label', tile.label));
    caption.appendChild(statusDot(tile.status, tile.status_text));
    if (tile.headline_metric) {
      caption.appendChild(el('span', 'tile__metric', tile.headline_metric));
    }
    figure.appendChild(caption);

    function open() { window.wallApp.openLightbox(tile); }
    figure.addEventListener('click', open);
    figure.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); open(); }
    });

    return figure;
  }

  function kpiEl(kpi) {
    var node = el('div', 'kpi kpi--' + kpi.status);
    node.appendChild(el('span', 'kpi__value', kpi.value));
    node.appendChild(el('span', 'kpi__label', kpi.label));
    return node;
  }

  function varFooter(label, disclaimer) {
    var footer = el('div', 'var-footer');
    footer.appendChild(el('strong', 'var-footer__value', label));
    footer.appendChild(el('span', 'var-footer__note', disclaimer));
    return footer;
  }

  /* ---------- Use-case scene: tile wall dominant, locator demoted ---------- */

  function useCase(scene, data) {
    var root = el('div', 'scene scene--usecase');

    var kpis = el('div', 'kpi-rail');
    (scene.kpis || []).forEach(function (kpi) { kpis.appendChild(kpiEl(kpi)); });
    root.appendChild(kpis);

    var main = el('div', 'usecase-main');

    var wall = el('div', 'tile-wall');
    wall.setAttribute('data-count', String((scene.tiles || []).length));
    (scene.tiles || []).forEach(function (tile) { wall.appendChild(tileEl(tile)); });
    main.appendChild(wall);

    var rail = el('aside', 'usecase-rail');

    var locatorBox = el('div', 'locator-box');
    locatorBox.appendChild(el('p', 'rail-label', 'Locator'));
    locatorBox.appendChild(locatorSvg(scene.locator));
    rail.appendChild(locatorBox);

    var listBox = el('div', 'rail-list');
    var rows = scene.corridors || scene.sites || scene.ports || [];
    listBox.appendChild(el('p', 'rail-label',
      scene.corridors ? 'Corridor watchlist'
        : scene.ports ? 'Terminal status' : 'Sites for review'));

    rows.slice(0, 6).forEach(function (row) {
      var item = el('div', 'rail-list__row');
      item.appendChild(el('span', 'rail-list__name', row.name));
      item.appendChild(statusDot(row.status, row.status_text));
      item.appendChild(el('span', 'rail-list__value', row.var_label || ''));
      listBox.appendChild(item);
    });
    rail.appendChild(listBox);

    rail.appendChild(varFooter(scene.var_label, data.disclaimer));
    main.appendChild(rail);

    root.appendChild(main);
    return root;
  }

  /* ---------- Overview scene: the infographic, alive ---------- */

  function panelEl(panel, disclaimer) {
    var node = el('section', 'panel');

    var head = el('header', 'panel__head');
    head.appendChild(el('span', 'panel__number', String(panel.number)));
    var titles = el('div', 'panel__titles');
    titles.appendChild(el('h2', 'panel__title', panel.title));
    titles.appendChild(el('p', 'panel__subtitle', panel.subtitle));
    head.appendChild(titles);
    node.appendChild(head);

    var tiles = el('div', 'panel__tiles');
    (panel.tiles || []).forEach(function (tile) { tiles.appendChild(tileEl(tile)); });
    node.appendChild(tiles);

    var list = el('ul', 'panel__bullets');
    (panel.bullets || []).forEach(function (bullet) {
      list.appendChild(el('li', null, bullet));
    });
    node.appendChild(list);

    node.appendChild(varFooter(panel.var_label, disclaimer));
    return node;
  }

  function overview(scene, data) {
    var root = el('div', 'scene scene--overview');

    var panels = el('div', 'panels');
    (scene.panels || []).forEach(function (panel) {
      panels.appendChild(panelEl(panel, data.disclaimer));
    });
    root.appendChild(panels);

    var band = el('div', 'total-band');
    band.appendChild(el('span', 'total-band__label',
      'Illustrative total value better protected'));
    band.appendChild(el('strong', 'total-band__value',
      data.headline.total_var_label));
    root.appendChild(band);

    return root;
  }

  window.wallRenderers = {
    overview: overview, useCase: useCase,
    locatorSvg: locatorSvg, tileEl: tileEl
  };
}());
```

- [ ] **Step 2: Load it before `app.js` in `dsi_command_center/wall/index.html`**

Replace the single script tag with:

```html
  <script src="renderers.js"></script>
  <script src="app.js"></script>
```

`renderers.js` must load first — `app.js` reads `window.wallRenderers` on its first render.

- [ ] **Step 3: Commit**

```bash
git add dsi_command_center/wall/renderers.js dsi_command_center/wall/index.html
git commit -m "feat(dsi-cc): imagery-first scene renderers and reference triptych"
```

---

### Task 18: Wall styles and browser verification

**Files:**
- Create: `dsi_command_center/wall/styles.css`

**Interfaces:**
- Consumes: the tokens from Task 15 and the class names emitted by Task 17.
- Produces: no JavaScript interface. The deliverable is a wall that renders correctly at 1920x1080 and 3840x2160 with zero console errors.

- [ ] **Step 1: Write `dsi_command_center/wall/styles.css`**

```css
/* Layout for the DSI wall. Read from 3-8 metres: large type, high contrast,
   generous spacing, and no element below the 20px floor set in tokens.css. */

*, *::before, *::after { box-sizing: border-box; }

html, body {
  margin: 0;
  height: 100%;
  background: var(--ui-background);
  color: var(--text-02);
  font-family: 'IBM Plex Sans', 'Helvetica Neue', Arial, sans-serif;
  font-size: var(--fs-body);
  overflow: hidden;
}

body.is-cursor-hidden { cursor: none; }

.wall {
  display: grid;
  grid-template-rows: auto 1fr auto auto auto;
  gap: var(--space-2);
  height: 100vh;
  padding: var(--space-3) var(--space-4);
  transition: transform 1s linear;  /* burn-in shift, imperceptible */
}

/* ---------- Header ---------- */

.wall-header {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: var(--space-3);
  border-bottom: 1px solid var(--ui-03);
  padding-bottom: var(--space-2);
}

.wall-header__title {
  margin: 0;
  font-size: var(--fs-panel);
  font-weight: 600;
  color: var(--text-01);
  letter-spacing: 0.01em;
}

.wall-header__subtitle {
  margin: 0.2rem 0 0;
  font-size: var(--fs-body);
  color: var(--text-helper);
}

.wall-header__meta {
  display: flex;
  align-items: center;
  gap: var(--space-2);
  font-size: var(--fs-body);
  color: var(--text-helper);
  white-space: nowrap;
}

.chip {
  border: 1px solid var(--ui-03);
  border-radius: 1rem;
  padding: 0.2rem 0.8rem;
  font-size: var(--fs-body);
  letter-spacing: 0.08em;
  color: var(--text-02);
}

.chip--stale {
  border-color: var(--support-warning);
  color: var(--support-warning);
}

.chip--scenario {
  border-color: var(--interactive);
  color: var(--interactive);
}

/* ---------- Scene transition ---------- */

.scene-body { min-height: 0; }

.scene-body--entering .scene {
  animation: scene-enter var(--transition-scene) ease-out both;
}

@keyframes scene-enter {
  from { opacity: 0; transform: translateY(8px); }
  to   { opacity: 1; transform: none; }
}

.scene { height: 100%; }

/* ---------- Use-case scene: tile wall dominant ---------- */

.scene--usecase {
  display: grid;
  grid-template-rows: auto 1fr;
  gap: var(--space-3);
}

.kpi-rail {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: var(--space-2);
}

.kpi {
  background: var(--ui-01);
  border-left: 4px solid var(--interactive);
  padding: var(--space-2) var(--space-3);
}

.kpi--high { border-left-color: var(--status-high); }
.kpi--medium { border-left-color: var(--status-medium); }
.kpi--clear { border-left-color: var(--status-clear); }
.kpi--neutral { border-left-color: var(--ui-03); }

.kpi__value {
  display: block;
  font-size: var(--fs-kpi);
  font-weight: 600;
  line-height: 1.05;
  color: var(--text-01);
  font-variant-numeric: tabular-nums;
}

.kpi__label {
  display: block;
  margin-top: 0.3rem;
  font-size: var(--fs-body);
  color: var(--text-helper);
  letter-spacing: 0.06em;
}

/* D+ : imagery takes roughly three quarters of the width. */
.usecase-main {
  display: grid;
  grid-template-columns: 3.2fr 1fr;
  gap: var(--space-3);
  min-height: 0;
}

.tile-wall {
  display: grid;
  gap: var(--space-2);
  grid-template-columns: repeat(4, 1fr);
  grid-auto-rows: 1fr;
  min-height: 0;
}

.tile-wall[data-count="1"],
.tile-wall[data-count="2"] { grid-template-columns: repeat(2, 1fr); }
.tile-wall[data-count="3"] { grid-template-columns: repeat(3, 1fr); }
.tile-wall[data-count="4"],
.tile-wall[data-count="6"] { grid-template-columns: repeat(3, 1fr); }

.tile {
  position: relative;
  margin: 0;
  overflow: hidden;
  background: var(--ui-01);
  border: 1px solid var(--ui-03);
  border-top-width: 4px;
  min-height: 0;
}

.tile--high { border-top-color: var(--status-high); }
.tile--medium { border-top-color: var(--status-medium); }
.tile--clear { border-top-color: var(--status-clear); }

.tile:focus-visible { outline: 3px solid var(--interactive); outline-offset: 2px; }

.tile__img { width: 100%; height: 100%; object-fit: cover; display: block; }

.tile__unavailable {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 0.4rem;
  height: 100%;
  padding: var(--space-2);
  text-align: center;
  color: var(--text-helper);
  background: repeating-linear-gradient(
    45deg, var(--ui-01), var(--ui-01) 10px, var(--ui-02) 10px, var(--ui-02) 20px);
}

.tile__unavailable-note { font-size: var(--fs-tile); }

.tile__caption {
  position: absolute;
  left: 0; right: 0; bottom: 0;
  display: flex;
  align-items: center;
  gap: var(--space-2);
  padding: 0.5rem 0.8rem;
  background: rgba(22, 22, 22, 0.88);
  font-size: var(--fs-tile);
}

.tile__label { color: var(--text-01); font-weight: 500; }
.tile__metric { margin-left: auto; color: var(--text-02); font-variant-numeric: tabular-nums; }

/* Status is colour PLUS text, always. */
.status { display: inline-flex; align-items: center; gap: 0.4rem; }

.status__dot {
  width: 0.7rem; height: 0.7rem;
  border-radius: 50%;
  flex: none;
}

.status__dot--high { background: var(--status-high); }
.status__dot--medium { background: var(--status-medium); }
.status__dot--clear { background: var(--status-clear); }

.status__text { color: var(--text-02); white-space: nowrap; }

/* ---------- Right rail: locator demoted, watchlist ---------- */

.usecase-rail {
  display: grid;
  grid-template-rows: auto 1fr auto;
  gap: var(--space-2);
  min-height: 0;
}

.rail-label {
  margin: 0 0 var(--space-1);
  font-size: var(--fs-tile);
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--text-helper);
}

.locator-box, .rail-list {
  background: var(--ui-01);
  border: 1px solid var(--ui-03);
  padding: var(--space-2);
  min-height: 0;
}

.locator { width: 100%; height: auto; display: block; }
.locator__grid { stroke: var(--ui-03); stroke-width: 0.15; }
.locator__point--high { fill: var(--status-high); }
.locator__point--medium { fill: var(--status-medium); }
.locator__point--clear { fill: var(--status-clear); }

.rail-list { overflow: hidden; }

.rail-list__row {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 0.3rem var(--space-2);
  padding: 0.5rem 0;
  border-bottom: 1px solid var(--ui-03);
  font-size: var(--fs-tile);
}

.rail-list__name { color: var(--text-01); }
.rail-list__value { grid-column: 1 / -1; color: var(--text-helper); font-variant-numeric: tabular-nums; }

.var-footer {
  background: var(--ui-01);
  border-left: 4px solid var(--interactive);
  padding: var(--space-2);
}

.var-footer__value {
  display: block;
  font-size: var(--fs-panel);
  color: var(--text-01);
  font-variant-numeric: tabular-nums;
}

.var-footer__note {
  display: block;
  margin-top: 0.2rem;
  font-size: var(--fs-tile);
  color: var(--text-helper);
}

/* ---------- Overview scene: the reference triptych ---------- */

.scene--overview {
  display: grid;
  grid-template-rows: 1fr auto;
  gap: var(--space-3);
  min-height: 0;
}

.panels {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: var(--space-3);
  min-height: 0;
}

.panel {
  display: grid;
  grid-template-rows: auto auto 1fr auto;
  gap: var(--space-2);
  background: var(--ui-01);
  border: 1px solid var(--ui-03);
  padding: var(--space-3);
  min-height: 0;
}

.panel__head { display: flex; gap: var(--space-2); align-items: flex-start; }

.panel__number {
  flex: none;
  width: 2.2rem; height: 2.2rem;
  display: flex; align-items: center; justify-content: center;
  background: var(--interactive);
  color: var(--ui-background);
  font-weight: 600;
  font-size: var(--fs-body);
}

.panel__title {
  margin: 0;
  font-size: var(--fs-panel);
  font-weight: 600;
  color: var(--text-01);
  line-height: 1.15;
}

.panel__subtitle { margin: 0.2rem 0 0; font-size: var(--fs-body); color: var(--text-helper); }

.panel__tiles { display: grid; grid-template-columns: 1fr 1fr; gap: var(--space-2); min-height: 0; }
.panel__tiles .tile { aspect-ratio: 4 / 3; }

.panel__bullets { margin: 0; padding-left: 1.2rem; color: var(--text-02); line-height: 1.6; }
.panel__bullets li { margin-bottom: 0.4rem; }

.total-band {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: var(--space-3);
  background: var(--interactive);
  color: var(--ui-background);
  padding: var(--space-2) var(--space-4);
}

.total-band__label { font-size: var(--fs-body); letter-spacing: 0.08em; }
.total-band__value { font-size: var(--fs-headline); line-height: 1; font-variant-numeric: tabular-nums; }

/* ---------- Ticker, filmstrip, disclaimer ---------- */

.ticker {
  background: #2d0709;
  border: 1px solid #5c1f24;
  border-left: 4px solid var(--support-error);
  color: #ff8389;
  padding: var(--space-2) var(--space-3);
  font-size: var(--fs-body);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.filmstrip { display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: var(--space-2); }

.filmstrip__item {
  position: relative;
  overflow: hidden;
  background: var(--ui-01);
  border: 1px solid var(--ui-03);
  color: var(--text-helper);
  font: inherit;
  font-size: var(--fs-body);
  padding: var(--space-2);
  text-align: left;
  cursor: pointer;
}

.filmstrip__item--active { border-color: var(--interactive); color: var(--interactive); }

.filmstrip__progress {
  position: absolute;
  left: 0; bottom: 0; height: 3px;
  background: var(--interactive);
  animation: filmstrip-progress linear both;
}

@keyframes filmstrip-progress { from { width: 0; } to { width: 100%; } }

@media (prefers-reduced-motion: reduce) {
  .filmstrip__progress { animation: none; width: 100%; }
}

body.is-wall-mode .filmstrip__item { cursor: default; }

.disclaimer { margin: 0; font-size: var(--fs-tile); color: var(--text-helper); text-align: right; }

/* ---------- Overlays ---------- */

.lightbox, .assumptions {
  position: fixed;
  inset: 0;
  z-index: 10;
  background: rgba(22, 22, 22, 0.96);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: var(--space-3);
  padding: var(--space-4);
}

.lightbox__close, .assumptions__close {
  position: absolute;
  top: var(--space-3); right: var(--space-3);
  background: var(--ui-01);
  border: 1px solid var(--ui-03);
  color: var(--text-01);
  font: inherit;
  font-size: var(--fs-body);
  padding: var(--space-1) var(--space-3);
  cursor: pointer;
}

.lightbox__figure { margin: 0; display: flex; flex-direction: column; gap: var(--space-2); align-items: center; }
.lightbox__figure img { max-width: 70vw; max-height: 72vh; border: 1px solid var(--ui-03); }
.lightbox__figure figcaption { font-size: var(--fs-panel); color: var(--text-01); }

.assumptions { align-items: stretch; justify-content: flex-start; }
.assumptions h2 { margin: 0; font-size: var(--fs-panel); color: var(--text-01); }
.assumptions__lede { margin: 0; color: var(--text-helper); }

.assumptions pre {
  margin: 0;
  overflow: auto;
  background: var(--ui-01);
  border: 1px solid var(--ui-03);
  padding: var(--space-3);
  font-family: 'IBM Plex Mono', monospace;
  font-size: var(--fs-body);
  color: var(--text-02);
  line-height: 1.6;
}

/* ---------- Setup error ---------- */

.setup-error {
  display: flex;
  flex-direction: column;
  gap: var(--space-2);
  align-items: center;
  justify-content: center;
  height: 100vh;
  padding: var(--space-4);
  text-align: center;
}

.setup-error h1 { margin: 0; font-size: var(--fs-panel); color: var(--text-01); }

.setup-error pre {
  background: var(--ui-01);
  border: 1px solid var(--ui-03);
  padding: var(--space-3);
  font-family: 'IBM Plex Mono', monospace;
  font-size: var(--fs-body);
  color: var(--text-02);
  max-width: 90vw;
  overflow-x: auto;
}
```

- [ ] **Step 2: Start the wall in the Browser pane**

Use `preview_start` with `{"name": "dsi-command-center-wall"}`. It serves `dsi_command_center/wall` on port 8777.

- [ ] **Step 3: Verify the wall loads with zero console errors**

Call `read_console_messages` with `onlyErrors: true`.
Expected: an empty list. Any error here is a defect — fix it before continuing.

- [ ] **Step 4: Verify the overview scene renders three panels and the total band**

Call `read_page`.
Expected: three `panel__title` headings reading "Disaster Corridor Early Warning", "Land-Use and Operational Change", and "Port and Export Corridor Bottleneck"; a `total-band__value` containing `USD`; the disclaimer text `Illustrative scenario · not audited actual savings.`

- [ ] **Step 5: Verify every scene renders and the tile wall is imagery-first**

Run via `javascript_tool`:

```javascript
(function () {
  var report = [];
  for (var i = 0; i < window.wallApp.state.data.scenes.length; i++) {
    window.wallApp.goTo(i);
    var wall = document.querySelector('.tile-wall');
    report.push({
      scene: window.wallApp.state.data.scenes[i].id,
      tiles: document.querySelectorAll('.tile').length,
      images: document.querySelectorAll('.tile__img').length,
      unavailable: document.querySelectorAll('.tile__unavailable').length,
      tileWallWidth: wall ? Math.round(wall.getBoundingClientRect().width) : null,
      locatorWidth: document.querySelector('.locator')
        ? Math.round(document.querySelector('.locator').getBoundingClientRect().width) : null
    });
  }
  window.wallApp.goTo(0);
  return report;
}())
```

Expected: four entries. Every use-case scene reports `tiles > 0` and `unavailable === 0`, and its `tileWallWidth` is at least twice its `locatorWidth` — that ratio is the D+ direction made checkable.

- [ ] **Step 6: Verify no image is broken**

Run via `javascript_tool`:

```javascript
Array.prototype.filter.call(document.querySelectorAll('.tile__img'), function (img) {
  return !img.complete || img.naturalWidth === 0;
}).map(function (img) { return img.src; })
```

Expected: `[]`

- [ ] **Step 7: Verify the type floor holds**

Run via `javascript_tool`:

```javascript
Array.prototype.filter.call(document.querySelectorAll('.wall *'), function (node) {
  if (!node.textContent.trim() || node.children.length) { return false; }
  var size = parseFloat(window.getComputedStyle(node).fontSize);
  return size < 15;  // tile labels sit at 16px; anything under 15 is a defect
}).map(function (node) {
  return node.className + ' @ ' + window.getComputedStyle(node).fontSize;
})
```

Expected: `[]`

- [ ] **Step 8: Verify keyboard control and mode switching**

Run via `javascript_tool`:

```javascript
(function () {
  function press(key) {
    document.dispatchEvent(new KeyboardEvent('keydown', { key: key, bubbles: true }));
  }
  var result = {};
  press('2'); result.afterTwo = window.wallApp.state.sceneIndex;
  press('0'); result.afterZero = window.wallApp.state.sceneIndex;
  press('m'); result.mode = window.wallApp.state.mode;
  press('a'); result.assumptionsOpen = !document.getElementById('assumptions').hidden;
  press('Escape'); result.assumptionsClosed = document.getElementById('assumptions').hidden;
  press(' '); result.paused = window.wallApp.state.paused;
  press(' ');
  press('m');
  return result;
}())
```

Expected: `{afterTwo: 2, afterZero: 0, mode: "briefing", assumptionsOpen: true, assumptionsClosed: true, paused: true}`

- [ ] **Step 9: Verify scenario cycling swaps the numbers without a refetch**

Run via `javascript_tool`:

```javascript
(function () {
  function press(key) {
    document.dispatchEvent(new KeyboardEvent('keydown', { key: key, bubbles: true }));
  }
  var seen = [];
  var total = (window.wallApp.state.data.variants || []).length + 1;
  for (var i = 0; i < total; i++) {
    seen.push({
      index: window.wallApp.state.variantIndex,
      chip: document.getElementById('scenario-chip').hidden
        ? null : document.getElementById('scenario-chip').textContent,
      headline: document.querySelector('.total-band__value')
        ? document.querySelector('.total-band__value').textContent : null
    });
    press('s');
  }
  return { states: seen, wrappedBackToBaseline: window.wallApp.state.variantIndex === 0 };
}())
```

Expected: `states` has one entry per scenario plus the baseline; the first has `index: 0` and `chip: null`; every later entry has a `chip` naming its scenario; at least one `headline` differs from the baseline's; and `wrappedBackToBaseline` is `true`.

- [ ] **Step 10: Verify the degraded states**

Temporarily rename the data file, reload, and confirm the setup message appears rather than a blank screen:

```bash
mv dsi_command_center/wall/data/wall.json dsi_command_center/wall/data/wall.json.bak
```

Reload via `navigate` to the same URL, then `read_page`.
Expected: the heading "No wall data found" and the build command visible.

Restore it:

```bash
mv dsi_command_center/wall/data/wall.json.bak dsi_command_center/wall/data/wall.json
```

Reload and confirm the wall returns.

- [ ] **Step 11: Verify both target resolutions**

Call `resize_window` with `{"width": 1920, "height": 1080}`, then `computer` with `{"action": "screenshot"}`.
Then `resize_window` with `{"width": 3840, "height": 2160}` and screenshot again.

Expected in both: no horizontal scrollbar, no clipped panel, no overlapping text. Confirm no overflow with `javascript_tool`:

```javascript
({ scrollW: document.documentElement.scrollWidth,
   clientW: document.documentElement.clientWidth })
```

Expected: `scrollW <= clientW`.

- [ ] **Step 12: Share the screenshots with the user**

Send the 1920x1080 screenshot of the overview scene and of one use-case scene.

- [ ] **Step 13: Commit**

```bash
git add dsi_command_center/wall/styles.css
git commit -m "feat(dsi-cc): wall styles for command-center display"
```

---

## Sprint 6 — Deployment and documentation

### Task 19: Hugging Face Space, CI workflow, and demo guide

The wall is static files, so this deploys as an HF `static` Space — no Docker, no runtime Python, no cold start. The build artifact is already committed, so the Space works the moment it is pushed.

**Files:**
- Create: `deploy/hf-spaces-dsi-cc/README.md`
- Create: `.github/workflows/deploy-hf-spaces-dsi-cc.yml`
- Create: `dsi_command_center/DEMO_GUIDE.md`
- Modify: `deploy/hf-spaces-dsi/Dockerfile` (confirm `geo_core/` is copied, from Task 1 Step 9)

**Interfaces:**
- Consumes: `dsi_command_center/wall/` including its committed `data/`.
- Produces: an HF Space at `kuntumseroja/dsi-command-center`.

- [ ] **Step 1: Write `deploy/hf-spaces-dsi-cc/README.md`**

The YAML front matter is what tells Hugging Face this is a static Space. Note the deliberate absence of an emoji in the body copy; the `emoji` front-matter key is an HF Spaces requirement, not UI copy.

```markdown
---
title: DSI Geospatial Risk Command
emoji: 📡
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# DSI Geospatial Risk Command Center

A command-center wall display for Danantara Sumber Daya Indonesia, covering
three geospatial use cases across CPO, Coal, and Ferro Alloy:

1. Disaster corridor early warning
2. Land-use, environmental footprint, and operational change monitoring
3. Port, coastal, and export corridor bottleneck early warning

Built on TerraMind, IBM and ESA's Earth-observation foundation model.

## Using it

- Press `F` for fullscreen. The wall advances between scenes on its own.
- Press `M` to switch to briefing mode, which pauses the timer and lets you
  drive it. Then `0` `1` `2` `3` jump between scenes, clicking a tile enlarges
  it, and `A` opens the assumptions behind every figure.

## What the numbers are

Every monetary figure is an illustrative scenario, not audited actual savings.
They are computed from a small parametric model whose assumptions are on
screen behind the `A` key. The most contestable of them, `protection_uplift`,
is an assumption rather than a measurement.

All asset, corridor, and hazard data is curated from public sources and is
approximate. No DSI-internal data is used.
```

- [ ] **Step 2: Write `.github/workflows/deploy-hf-spaces-dsi-cc.yml`**

```yaml
name: Deploy DSI Command Center to Hugging Face Spaces

on:
  push:
    branches:
      - main
    paths:
      - 'dsi_command_center/wall/**'
      - 'deploy/hf-spaces-dsi-cc/**'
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
          mkdir -p /tmp/hf-deploy-dsi-cc
          cp deploy/hf-spaces-dsi-cc/README.md /tmp/hf-deploy-dsi-cc/
          cp -r dsi_command_center/wall/. /tmp/hf-deploy-dsi-cc/

          if [ ! -f /tmp/hf-deploy-dsi-cc/data/wall.json ]; then
            echo "ERROR: wall/data/wall.json is missing. Run the build and commit it."
            exit 1
          fi

          echo "=== Deployment staging ready ==="
          find /tmp/hf-deploy-dsi-cc -type f | wc -l | xargs echo "Total files:"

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
              folder_path="/tmp/hf-deploy-dsi-cc",
              repo_id="kuntumseroja/dsi-command-center",
              repo_type="space",
              commit_message=f"Auto-deploy from GitHub (commit: {os.environ.get('GITHUB_SHA', 'unknown')[:8]})",
              delete_patterns=["*"],
          )
          print("Deployed to https://huggingface.co/spaces/kuntumseroja/dsi-command-center")
          PYEOF
```

- [ ] **Step 3: Add a CI job that runs the test suite**

Append to `.github/workflows/deploy-hf-spaces-dsi-cc.yml`, above the `deploy` job, and add `needs: test` to the `deploy` job:

```yaml
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.12'
      - name: Install test dependencies
        run: |
          pip install numpy scipy rasterio geopandas shapely pyproj \
                      Pillow PyYAML jsonschema pytest
      - name: Run the pure test suite
        run: python -m pytest geo_core dsi_command_center -q
```

The pipeline modules that need `torch`/`terratorch` import them lazily, so the suite runs without them. If any test fails here on a missing heavy dependency, that import needs moving inside its function rather than being installed in CI.

- [ ] **Step 4: Write `dsi_command_center/DEMO_GUIDE.md`**

```markdown
# DSI Geospatial Risk Command Center — Demo Guide

## What this is

A command-center wall display for Danantara Sumber Daya Indonesia, covering
three geospatial use cases across CPO, Coal, and Ferro Alloy:

1. **Disaster Corridor Early Warning** — supply corridor exposure and
   disruption assessment across mines, mills, smelters, roads, rail, barge
   routes, and ports.
2. **Land-Use, Environmental Footprint & Operational Change Monitoring** —
   bitemporal optical and SAR change detection over plantations, mine areas,
   and smelter surroundings.
3. **Port, Coastal & Export Corridor Bottleneck Early Warning** — coastal
   flood exposure, route accessibility, and area-based queue and stockpile
   proxies at export terminals.

## Running it

The wall is static files. It needs no GPU, no network, and no Python at
display time.

```bash
python3 -m http.server 8777 --directory dsi_command_center/wall
```

Then open http://localhost:8777 and press `F`.

## Rebuilding the data

Synthetic mode — deterministic, no network, no model, takes seconds:

```bash
venv/bin/python -m dsi_command_center.pipeline.build --synthetic \
  --built-at "$(date -Iseconds)"
```

Real mode — downloads Sentinel-2 and Sentinel-1 imagery and runs TerraMind.
Minutes on a GPU, hours on CPU:

```bash
venv/bin/python -m dsi_command_center.pipeline.build --built-at "$(date -Iseconds)"
```

Every scenario event in the registry is built into the payload automatically,
so the wall can switch between them live. Press `S` during a briefing.

## Driving it in a meeting

| Key | Action |
|---|---|
| `F` | Fullscreen |
| `M` | Switch between Ops Wall and Briefing |
| `Space` | Pause or resume the auto-advance |
| `0` `1` `2` `3` | Jump to a scene |
| `S` | Cycle scenario: baseline, then each event in the registry |
| `A` | Show the assumptions behind every figure |
| Click a tile | Enlarge it with that site's full metrics |
| `Esc` | Close any overlay |

Add `?mode=wall` to the URL so a kiosk boots straight into unattended mode.

## Known limitations

1. The asset registry is curated from public sources and approximate. It is
   not DSI's asset master. See `registry/PROVENANCE.md`.
2. Sentinel-2 at 10 m cannot resolve vessels, trucks, or individual stockpile
   piles. Queue and stockpile metrics are **area proxies** and are labelled as
   such on screen.
3. `protection_uplift` in the value model is an assumption, not a
   measurement. It is the most contestable number in the system.
4. Hazard susceptibility bands are simplified public references, not
   engineering-grade hazard models.
5. Scenario events are authored, not live feeds.
6. TerraMind's land-cover scheme has no mining or smelter class; bare ground,
   built area, and scrub stand in as a disturbance proxy.
7. Registry AOIs are 2.4 km squares matched to the tile footprint, not
   licensed concession boundaries. Boundary-excursion metrics therefore report
   nothing in the demo registry — real boundaries would make them meaningful.
8. Figures are as fresh as the last build. The wall shows a `DATA STALE` chip
   past the threshold in `economics.yaml`.
```

- [ ] **Step 5: Verify the deployment staging works locally**

```bash
rm -rf /tmp/hf-check && mkdir -p /tmp/hf-check
cp deploy/hf-spaces-dsi-cc/README.md /tmp/hf-check/
cp -r dsi_command_center/wall/. /tmp/hf-check/
test -f /tmp/hf-check/data/wall.json && test -f /tmp/hf-check/index.html && echo "staging ok"
```

Expected: `staging ok`

- [ ] **Step 6: Serve the staged copy and confirm it renders standalone**

Use `preview_start` with `{"url": "http://localhost:8778"}` after starting:

```bash
python3 -m http.server 8778 --directory /tmp/hf-check
```

Then `read_console_messages` with `onlyErrors: true`.
Expected: an empty list — the staged copy must work with no repo around it.

- [ ] **Step 7: Run the full test suite one final time**

Run: `venv/bin/python -m pytest geo_core dsi_demo dsi_command_center -q`
Expected: PASS, no failures. This includes the untouched `dsi_demo` suite, which is the guard on the `geo_core` refactor.

- [ ] **Step 8: Commit**

```bash
git add deploy/hf-spaces-dsi-cc .github/workflows/deploy-hf-spaces-dsi-cc.yml dsi_command_center/DEMO_GUIDE.md
git commit -m "feat(dsi-cc): static HF Space deploy, CI, and demo guide"
```

---

## Done

At this point:

- `geo_core/` holds the shared, domain-free geospatial modules, and `dsi_demo/` still passes its own suite.
- `dsi_command_center/` builds a validated `wall.json` plus imagery tiles from a checked-in registry, in synthetic mode with no network or GPU, and in real mode via Sentinel-2, Sentinel-1, and TerraMind.
- The wall renders four scenes on a large display, imagery-first, in Ops Wall and Briefing modes, with every assumption on screen behind one key.
- It deploys as a static Hugging Face Space that needs no runtime.
