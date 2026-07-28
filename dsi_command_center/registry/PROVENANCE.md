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

## Land-cover classification: TerraMind's "Snow/Ice" class

TerraMind classifies every scene into its own ESA WorldCover-style scheme,
which includes a class 9 the model itself calls "Snow/Ice". Every asset in
`assets.geojson` is equatorial lowland Indonesia -- latitudes roughly 6S to
3N, near sea level -- where snow and ice are physically impossible. Measured
on the real classified rasters, class 9 covers a large share of some sites
(for example, well over half of Adaro Tabalong and Bukit Asam), sitting on
pits and spoil heaps, not snowfields.

This wall therefore relabels class 9 as "Bright bare surface (spoil, rock,
or cloud)" everywhere it is shown -- the legend, the palette, and
`core/lulc.py` -- and counts it toward the disturbed-footprint proxy
alongside bare ground, built area, and scrub, since excluding the brightest,
most obviously mined ground from that metric was undercounting the largest
sites.

The honest limitation of this fix: distinguishing spoil from cloud reliably
needs the Sentinel-2 scene-classification band, which this pipeline does not
fetch. A heavily clouded scene can therefore inflate a site's class-9 share
and, with it, its disturbed-footprint figure. This is a known limitation to
disclose, not a bug to silently correct here.

## Scope: twelve sites, not a national portfolio

Every value-at-risk figure this wall shows -- the headline total and every
use-case and corridor figure beneath it -- covers only the twelve sites in
this registry. It is not, and must not be presented as, a national headline
figure for Indonesia.

The four coal mines in this registry are roughly 19% of Indonesia's national
coal output, so this sample carries real weight for coal. Its CPO and ferro
alloy coverage is much thinner relative to national production in those
commodities. Because the sample is a meaningful but partial slice of one
commodity and a small slice of the others, a national-scope estimate covering
all of Indonesia's coal, CPO, and ferro alloy operations would be several
times larger than the figure this wall displays -- the two numbers are not
the same quantity and should never be quoted interchangeably.

No scaling or extrapolation factor is applied anywhere in the pipeline to
project this sample up to national coverage. The wall's figure is exactly
what these twelve sites produce, computed the same way regardless of how
that sample compares to the national total. Anyone citing this wall's
number alongside a national figure must say explicitly which one they mean.
