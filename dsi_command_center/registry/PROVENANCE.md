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
