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

Use `venv/bin/python`, not bare `python3` — the interpreter on this machine
that has the geospatial dependencies installed (rasterio, geopandas,
shapely, pyproj, TerraMind's stack) is the project's own virtualenv. Bare
`python3` will not have them.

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

There is no `--scenario` flag. Every scenario in the registry is built into
`wall.json` in a single run — one baseline scene set plus one variant per
registry scenario — so the wall can switch between them live. Press `S`
during a briefing to cycle through them.

## Driving it in a meeting

| Key | Action |
|---|---|
| `F` | Toggle fullscreen |
| `Space` | Pause or resume the auto-advance, without changing mode |
| `M` | Switch between Ops Wall and Briefing mode. Briefing mode stops the automatic scene advance so you can drive it manually |
| `0` `1` `2` `3` | Jump to a scene |
| `S` | Cycle scenario: baseline, then each event in the registry, in order |
| `A` | Show the assumptions behind every figure |
| Click a tile | Enlarge it with that site's full metrics |
| `Esc` | Close any overlay |

`Space` and `M` are different keys with different effects: `Space` only
pauses or resumes the timer, `M` swaps the whole display mode. Both work
in either mode.

Add `?mode=wall` or `?mode=briefing` to the URL to boot directly into that
mode — useful for a kiosk that should come up unattended in Ops Wall mode.

## What the headline number means — and doesn't

The wall's headline value-at-risk figure (currently USD 149-296M) is
labelled **"across 12 monitored sites"** — that is the scope of this demo
registry, not a national portfolio figure. A separate source infographic
for the wider Danantara programme frames it at USD 1.8-3.6B; that is a
different, national-scale quantity computed a different way. Do not carry
the wall's number into a room expecting it to reconcile with the deck's
number, and do not describe the wall's figure as programme-wide.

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
9. The headline value-at-risk figure covers only the 12 sites in this demo
   registry (labelled "across 12 monitored sites" on screen). It is not
   comparable to, and should not be quoted alongside, the national-scale
   USD 1.8-3.6B figure that appears in separate programme materials — those
   cover the whole Danantara programme and are computed on a different basis.
