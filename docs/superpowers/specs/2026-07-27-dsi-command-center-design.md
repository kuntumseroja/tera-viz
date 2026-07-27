# DSI Geospatial Risk Command Center — Design

**Date:** 2026-07-27
**Status:** Approved for planning
**Package:** `dsi_command_center/`

## Goal

Build a TerraMind-powered geospatial risk dashboard for **Danantara Sumber Daya Indonesia (DSI)**, implementing the three use cases in the IBM Consulting infographic *"How TerraMind Helps Danantara Sumber Daya Indonesia"*, designed to be displayed on a **large screen in a command center or meeting room**.

The display is the product. It must read from 3–8 metres, run unattended for days, and be drivable by a presenter in a briefing — without ever showing a spinner.

## Scope

Three use cases, covering **CPO, Coal, and Ferro Alloy**:

1. **Disaster Corridor Early Warning** — supply-corridor exposure and disruption assessment across mines, mills, smelters, roads, rail, barge routes, and ports.
2. **Land-Use, Environmental Footprint & Operational Change Monitoring** — bitemporal optical + SAR change detection over plantations, mine areas, and smelter surroundings.
3. **Port, Coastal & Export Corridor Bottleneck Early Warning** — coastal flood exposure, route accessibility, and area-based queue/stockpile proxies at export terminals.

**Coverage:** 12 monitored sites, 6 named corridors.
**Language:** English only.
**Data:** curated public/approximate sources, checked into the repo. No DSI-internal data.
**Value figures:** computed by a transparent parametric model, labelled illustrative throughout.

### Non-goals

- Not a replacement for `dsi_demo/`. That app (five export-governance use cases) stays as-is and keeps its own Hugging Face Space.
- No live hazard feeds, no runtime API calls. The wall works offline.
- No vessel, truck, or individual-stockpile detection. Sentinel-2 at 10 m cannot resolve them; every such metric here is an explicit area proxy.
- No user accounts, no persistence, no write path. The wall is read-only.
- No audited financial figures.

## Architecture

Two components that never run at the same time: a **slow offline build** and a **fast static wall**.

```
registry/*.geojson ─┐
                    ├─> pipeline.build ─> wall/data/{wall.json, tiles/*.png} ─> wall app
STAC (S2 + S1) ─────┘        │                                                    │
                             └─ TerraMind inference                    Ops Wall ──┴── Briefing
```

The wall app never computes and never invokes TerraMind. It renders `wall.json`. This is what makes the display instant, reproducible, and unbreakable in a meeting room with no GPU and no internet.

### Shared-code refactor

The four modules in `dsi_demo/` that carry no DSI domain semantics **move** to a new top-level `geo_core/` package:

| Module | Why it is domain-free |
|---|---|
| `change_detection.py` | Callers supply which LULC class IDs mean "disturbance" or "forest" |
| `composite_score.py` | Generic weighted fusion over arbitrary masks |
| `boundary_utils.py` | GeoJSON polygon → raster mask |
| `sar_ingest.py` | Sentinel-1 GRD STAC download + GCP warp |

Their tests move with them. Seven import sites in `dsi_demo/` update (`data_loader.py`, `dsi_analysis.py` ×2, `download_dsi_data.py`, and three test modules). Both apps then import `geo_core` — no vendored duplicates, and no coupling between the two apps' domain code. Both Dockerfiles copy `geo_core/`.

This is the only change to existing code.

### File structure

```
geo_core/
  __init__.py  change_detection.py  composite_score.py  boundary_utils.py  sar_ingest.py
  tests/

dsi_command_center/
  __init__.py
  registry/
    assets.geojson                # 12 sites
    corridors.geojson             # 6 corridors
    hazard_susceptibility.geojson # baseline bands
    scenarios/
      barito_flood.json
      sulawesi_seismic.json
      riau_haze.json
    economics.yaml                # every value-at-risk assumption
    PROVENANCE.md                 # source + accuracy note per layer
  core/
    registry.py                   # load + validate registry, hash it
    corridor_graph.py             # NEW — network model, hazard intersection, exposure propagation
    value_at_risk.py              # NEW — parametric VaR, pure
  usecases/
    uc1_disaster_corridor.py
    uc2_landuse_change.py
    uc3_port_bottleneck.py
  pipeline/
    fetch_imagery.py              # bitemporal S2 + S1 for the 12 sites
    analyze.py                    # TerraMind inference -> LULC / change rasters
    render_tiles.py               # imagery + change tiles as PNG
    build_scenes.py               # assembles wall.json
    build.py                      # CLI entrypoint
    wall_schema.json              # JSON Schema for wall.json
  wall/
    index.html  app.js  styles.css  tokens.css
    data/                         # committed build output (demo artifact)
      wall.json  tiles/*.png
  tests/

deploy/hf-spaces-dsi-cc/          # Dockerfile, nginx conf, README
.github/workflows/deploy-hf-spaces-dsi-cc.yml
.claude/launch.json               # entry for the Browser-pane preview
```

`wall/data/` is **committed**, not gitignored. It is the demo artifact — roughly 40 PNGs and one JSON, a few MB — and committing it means the Hugging Face Space and a meeting-room laptop work with no GPU and no build step.

## Registry

Curated from public sources, approximate, versioned, with `PROVENANCE.md` naming the source and stating the accuracy limit for every layer. Swapping in real DSI asset data is a file replacement, not a code change.

### Assets (12)

| # | Site | Commodity | Type | Region |
|---|---|---|---|---|
| 1 | Kideco — Paser | Coal | Mine | East Kalimantan |
| 2 | Adaro — Tabalong | Coal | Mine | South Kalimantan |
| 3 | Berau Coal — Berau | Coal | Mine | East Kalimantan |
| 4 | Bukit Asam — Muara Enim | Coal | Mine | South Sumatra |
| 5 | Rokan Hulu Estate | CPO | Plantation | Riau |
| 6 | Pelalawan Estate & Mill | CPO | Plantation + Mill | Riau |
| 7 | Kotawaringin Estate | CPO | Plantation | Central Kalimantan |
| 8 | IMIP Morowali | Ferro Alloy | Smelter park | Central Sulawesi |
| 9 | Konawe Smelter | Ferro Alloy | Smelter | Southeast Sulawesi |
| 10 | Tarahan Coal Terminal | Coal | Port | Lampung |
| 11 | Taboneo Anchorage | Coal | Port | South Kalimantan |
| 12 | Dumai Terminal | CPO | Port | Riau |

Each asset carries: `id`, `name`, `commodity`, `asset_type`, `lon`, `lat`, an AOI polygon, `throughput_tpd`, and a `source` string.

### Corridors (6)

| # | Corridor | Commodity | Path |
|---|---|---|---|
| 1 | Barito Barge | Coal | Adaro → Barito river barge → Taboneo |
| 2 | Paser Haul Road | Coal | Kideco → haul road → coastal loading |
| 3 | Berau River | Coal | Berau Coal → river barge → sea |
| 4 | Tanjung Enim Rail | Coal | Bukit Asam → rail → Tarahan |
| 5 | Riau CPO | CPO | Rokan Hulu + Pelalawan → mill → road → Dumai |
| 6 | Sulawesi Ferro Alloy | Ferro Alloy | Morowali + Konawe → in-park jetty → sea |

Each corridor is an ordered list of segments; each segment has a `mode` (road/rail/barge/sea), a LineString geometry, and a `throughput_tpd`. Corridors 1, 4, and 5 terminate at a registered port asset (Taboneo, Tarahan, Dumai respectively); corridors 2, 3, and 6 terminate at coastal loading points that are segment endpoints, not registered assets. UC3 scores only the three registered ports.

### Hazards

Baseline susceptibility polygons for five hazard types — **flood, landslide, wildfire/haze, volcanic ash, seismic** — each banded `low` / `medium` / `high`.

On top, three authored **scenario events** (`barito_flood`, `sulawesi_seismic`, `riau_haze`) that elevate susceptibility in a named footprint for a named window. The wall's resting state shows baseline only; activating a scenario makes exposure counts jump, corridors turn red, and value-at-risk climb — the moment a presenter uses to show the system reacting.

Scenarios are authored, not live. The wall labels them as such.

## Use-case computation

All scorers are **pure functions**: registry + rasters in, metrics dict out. No I/O, no model calls, individually testable.

### UC1 — Disaster Corridor Early Warning

**Inputs:** assets, corridors, hazard layer (+ optionally an active scenario), and per-site TerraMind-derived surface-condition rasters.

**Computation:**
1. Per asset — intersect its AOI with hazard bands → `static_exposure` (0–100).
2. **EO modulation** — where TerraMind detects standing water, flooded vegetation, or fresh disturbance adjacent to the asset or a corridor segment, escalate that segment's exposure. This is the genuine Earth-observation contribution; without it UC1 would be a static GIS overlay.
3. Per corridor — a corridor is only as good as its worst link, so combine `max(segment_exposure)` (hard blockage) with `mean(segment_exposure)` (general degradation) under weights in `economics.yaml`.
4. `disruption_days` — looked up per hazard type and exposure band from `economics.yaml`.
5. Value at risk — see below.

**Outputs:** ranked corridor watchlist, assets-in-hazard-zone count, exposure by commodity, alert lines, per-corridor VaR range.

### UC2 — Land-Use & Operational Change Monitoring

**Inputs:** bitemporal Sentinel-2 (and Sentinel-1 where cloud blocks optical) per site.

**Computation:** TerraMind classifies LULC at T0 and T1, then:
- `geo_core.change_detection.compute_footprint_growth` with commodity-specific disturbance classes → `changed_ha`, `growth_pct`, new-disturbance mask.
- `geo_core.composite_score.compute_disturbance_pressure` → spatial pressure score.
- `geo_core.composite_score.compute_boundary_excursion` where an AOI boundary exists → change falling outside it.
- Vegetation stress and flood-scar signals from the flooded-vegetation and water classes.
- Composite `review_priority` (0–100) fusing the above under weights in `economics.yaml`.

**Outputs per site:** the metrics above plus **four imagery tiles** — optical before, optical after, SAR, change mask — matching the infographic's grid.

### UC3 — Port & Export Corridor Bottleneck

**Inputs:** the three port sites, their approach corridors, coastal hazard bands.

**Computation:**
- Yard/stockpile footprint change within the port AOI (**area proxy**, not pile counting).
- Coastal flood exposure: water and flooded-vegetation classes inside the port AOI, combined with coastal susceptibility.
- Access-road exposure: exposure of corridor segments within a configured radius of the port.
- Queue proxy: change in bare/built area within designated laydown zones (**proxy**, not truck counting).
- `bottleneck_score` (0–100) and an estimated days-to-clear.

**Outputs:** per-port status, bottleneck ranking, VaR range.

Every proxy metric is labelled as a proxy in both the code and the on-screen copy.

## Value-at-risk model

One pure module, `core/value_at_risk.py`, driven entirely by `registry/economics.yaml`.

```
exposed_value  = throughput_tpd × price_usd_per_t × disruption_days × exposure_fraction
protected_value = exposed_value × uplift          # uplift is a range
```

`exposure_fraction` is the share of a corridor's throughput actually at risk, derived from the corridor exposure score in UC1 step 3 — a corridor scoring 100 puts its full throughput at risk, one scoring 40 puts 40% at risk. It is the single value that carries the satellite observation into the money figure.

`economics.yaml` holds, each as a `[lo, hi]` range with a comment naming its basis:

- commodity price per tonne (coal, CPO, ferro alloy)
- per-corridor throughput (tonnes/day)
- per-hazard disruption days by exposure band
- `protection_uplift` — the share of exposed value that earlier warning actually preserves

Because inputs are ranges, outputs are ranges, matching the infographic's `USD 0.8–1.5B` style. Calibrating so the three use-case totals land near the infographic's published ranges is a **tuning of the assumption file, not of the code** — and the file is on screen.

**`protection_uplift` is the most contestable number in the system.** It is an assumption, not a measurement. It is stated as a wide range, sourced in a comment, and rendered verbatim in the Assumptions panel.

Every value figure on the wall carries: *Illustrative scenario · not audited actual savings.*

## Wall UI/UX

Design direction **D+ — Reference Triptych, imagery-first**. Implementation should apply the `ui-design-pro` skill.

### Scene model

The wall is a list of scenes. Same list drives both modes.

| Scene | Layout |
|---|---|
| `overview` | The infographic, alive. Three numbered panels, bullet lists, per-use-case VaR footers, total band. Two imagery tiles per panel. This is the resting state and what an exec recognises on sight. |
| `uc1_disaster_corridor` | **Imagery-first.** An 8-tile satellite wall (2×4) dominates. Locator map demoted to a small inset. KPI rail on top, corridor watchlist, alert ticker. |
| `uc2_landuse_change` | **Imagery-first.** Before / after / SAR / change 4-up grids for the highest-priority sites. |
| `uc3_port_bottleneck` | **Imagery-first.** Port tiles with coastal-flood overlay, small locator inset, bottleneck ranking. |

Each tile carries: the site name, a status dot, **a text status label** (never colour alone), and its headline metric.

### Modes

**Ops Wall** — unattended. Auto-advances every 45 s, `overview → uc1 → uc2 → uc3 → overview`. No chrome. Cursor hidden after 3 s idle. Filmstrip shows a progress bar.

**Briefing** — presenter-driven. Timer paused. Keyboard: `0/1/2/3` jump to scene, `Space` pause/resume, `F` fullscreen, `A` toggle Assumptions panel, `S` cycle scenario (baseline → the three events), `M` switch mode, `Esc` close lightbox. Clicking a tile opens a lightbox with full-resolution imagery and that site's full metric set.

Mode is also settable by URL (`?mode=wall`) so a kiosk boots straight into the wall.

### Visual system

IBM Carbon, Gray-100 dark theme — correct default for a screen that is on all day.

| Token | Value | Use |
|---|---|---|
| `ui-background` | `#161616` | page |
| `ui-01` | `#262626` | panels, tiles |
| `ui-03` | `#393939` | borders |
| `text-01` | `#f4f4f4` | headlines, KPI values |
| `text-02` | `#c6c6c6` | body |
| `text-helper` | `#8d8d8d` | labels, captions |
| `interactive` | `#4589FF` | active state, links |
| `support-error` | `#FA4D56` | high risk |
| `support-warning` | `#F1C21B` | medium risk |
| `support-success` | `#42BE65` | clear |

Carbon's dark-theme colour variants, not the light-theme ones already in `dsi_demo/theme.py`. Typeface: IBM Plex Sans, with IBM Plex Mono for figures. Monoline pictograms only — no emoji, consistent with the existing design system.

### Legibility at distance

Target 1920×1080, must hold at 3840×2160. Root font-size set in `vw` so the entire scale is resolution-independent; everything else in `rem`.

| Element | Size at 1920 |
|---|---|
| Scene headline | 88 px |
| KPI value | 56–72 px |
| Panel heading | 28 px |
| Body / bullets | 20 px minimum |
| Tile label | 16 px |

20 px is the floor. Nothing on the wall goes below it.

### Behaviour

- **Motion** — 400 ms crossfade plus an 8 px rise on scene change. Honours `prefers-reduced-motion`. No spinners exist anywhere; the data is already loaded.
- **Burn-in mitigation** — the scene container shifts by 1 px on a 15-minute cycle. Real concern for an always-on display.
- **Freshness** — the header shows `built_at`. Past a configurable threshold (default 36 h) a persistent amber `DATA STALE` chip appears. The wall never misrepresents how current it is.
- **Degradation** — a missing tile PNG renders a labelled "imagery unavailable" state, not a broken image. A missing `wall.json` renders a setup message naming the build command.
- **Accessibility** — status is never encoded by colour alone; contrast meets WCAG AA against `#161616`; the lightbox is keyboard-reachable.

## `wall.json` contract

The single interface between pipeline and display. Governed by `pipeline/wall_schema.json`; the build validates against it before writing, so the two halves cannot drift.

```json
{
  "built_at": "2026-07-27T06:00:00+07:00",
  "registry_hash": "a91c…",
  "active_scenario": null,
  "headline": { "total_var_usd": [1.8e9, 3.6e9] },
  "assumptions": { "…verbatim economics.yaml…" },
  "scenes": [
    {
      "id": "uc1_disaster_corridor",
      "title": "Disaster Corridor Early Warning",
      "kpis": [{ "label": "Exposed value", "value": "USD 1.1B", "status": "high" }],
      "tiles": [{
        "site_id": "kideco_paser", "label": "Kideco · Paser", "status": "high",
        "status_text": "High exposure", "img": "tiles/kideco_after.png",
        "metrics": { "changed_ha": 412.0 }
      }],
      "alerts": ["FLOOD · Barito barge corridor · 3 assets · USD 210M"],
      "var_usd": [0.8e9, 1.5e9]
    }
  ]
}
```

## Testing

**Python (pytest):**
- Unit tests for every pure module: `corridor_graph`, `value_at_risk`, the three use-case scorers, `registry` validation.
- Moved `geo_core` tests continue to pass unchanged.
- `dsi_demo` test suite continues to pass after the import refactor — this is the guard on the only change to existing code.
- **Schema test** — `build_scenes` output validates against `wall_schema.json`.
- **Golden-file test** — a fixture registry plus small synthetic rasters produce a deterministic `wall.json` snapshot, so scoring changes surface as an explicit diff.

**Wall app:** verified through the Browser pane — loads with zero console errors, renders all four scenes, auto-advance fires, keyboard shortcuts work, and it holds up at 1920×1080 and 3840×2160. Checked against a `wall.json` with a missing tile and against no `wall.json` at all, to confirm both degraded states.

## Deployment

- `deploy/hf-spaces-dsi-cc/` — Dockerfile serving `wall/` as static files. No Python at runtime.
- `.github/workflows/deploy-hf-spaces-dsi-cc.yml`, mirroring the existing `deploy-hf-spaces-dsi.yml`.
- `.claude/launch.json` entry so the wall opens in the Browser pane during development.
- Meeting-room fallback: open `wall/index.html` from a local static server. No network required.

## Known limitations

Stated in the code, in `PROVENANCE.md`, and in the wall's About panel:

1. The asset registry is curated from public sources and approximate. It is not DSI's asset master.
2. Sentinel-2 at 10 m cannot resolve vessels, trucks, or individual stockpile piles. Queue and stockpile metrics are **area proxies**.
3. `protection_uplift` in the value model is an assumption, not a measurement.
4. Hazard susceptibility bands are simplified public references, not engineering-grade hazard models.
5. Scenario events are authored, not live feeds.
6. TerraMind's LULC scheme has no mining or smelter class; bare ground, built area, and scrub stand in as a disturbance proxy.
7. Figures are as fresh as the last build, not live to the minute.
