"""Assemble wall.json -- the single interface between pipeline and display.

Every payload is validated against wall_schema.json before it is written, so
the pipeline and the wall app cannot drift apart silently. The wall itself
never computes and never calls a model: everything it can show -- every
scenario, every tile, every locator pin -- ships precomputed in this one file.
"""
import json
import os

import jsonschema

from dsi_command_center.core.lulc import LULC_CLASSES
from dsi_command_center.core.status import status_text
from dsi_command_center.core.value_at_risk import DISCLAIMER, aggregate, format_range
from dsi_command_center.pipeline.render_tiles import LULC_PALETTE

SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wall_schema.json")

SCENE_IDS = ["overview", "uc1_disaster_corridor", "uc2_landuse_change",
             "uc3_port_bottleneck"]

# Minimum locator padding in degrees, applied even when every point in a
# scene collapses to a single location. Without a floor, a scene with one
# site (or several sites at the same point) would produce a zero-width
# bounding box that a point could sit exactly on the edge of, rather than
# inside.
_LOCATOR_MIN_PAD = 0.25
_LOCATOR_PAD_FRACTION = 0.15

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


def _tile_analysis(kind, metrics):
    """The one sentence under a tile saying what the imagery shows and means.

    Composed purely from `kind` and the real `metrics` already on the tile --
    never canned filler, never a number that isn't in `metrics`. This is the
    single place the wording lives, so the five `kind` meanings and the
    project's honesty rules only have to be gotten right once. Wording is
    plain-English on purpose -- this reaches an executive audience with no
    remote-sensing background, so it says what happened in ordinary words,
    then the number, rather than a jargon term like "disturbed-footprint
    growth versus baseline":

    - TerraMind's land-cover scheme has no mining/smelter/stockpile class
      (see core.lulc): bare ground, built area, and scrub are a disturbance
      PROXY, so this never says "detected a mine", only "cleared or built-up
      ground".
    - Port yard-change and access figures are AREA proxies, not vessel or
      truck counts -- kept consistent with `YARD_CHANGE_NOTE` /
      `QUEUE_NOTE` in usecases/uc3_port_bottleneck.py.
    - A figure already shown in `headline_metric` (e.g. changed_ha) is never
      repeated here; this adds interpretation, not repetition.
    - Where `metrics` doesn't carry the number a kind would ideally cite
      (e.g. no dominant-land-cover breakdown exists for `optical_before`),
      this says less rather than inventing one.
    """
    if kind == "optical_before":
        return ("The earlier satellite photo of this site -- the starting "
                 "point this site's other figures are compared against.")

    if kind == "sar":
        return ("A radar image of this site, not a regular photo -- radar "
                 "can see through cloud cover that blocks the satellite photos.")

    if kind == "classification":
        return ("The model's land-cover map of this same scene, colour-coded "
                 "by class -- see the legend for what each colour means.")

    if kind == "change":
        growth_pct = metrics.get("growth_pct")
        if growth_pct is not None:
            return (f"The areas highlighted in red show ground cleared, built "
                     f"on, or turned to scrub since the earlier photo -- about "
                     f"{growth_pct}% of the site. This flags changed ground, "
                     f"not a mine or stockpile.")
        return ("The areas highlighted in red show ground cleared, built on, "
                 "or turned to scrub since the earlier photo. This flags "
                 "changed ground, not a mine or stockpile.")

    if kind == "optical_after":
        growth_pct = metrics.get("growth_pct")
        if growth_pct is not None:
            if growth_pct > 0:
                return (f"Cleared, built-up, or bare ground at this site grew "
                         f"by {growth_pct}%, compared with the earlier "
                         f"satellite image.")
            return ("Cleared, built-up, or bare ground at this site has not "
                     "grown since the earlier satellite image.")

        yard_change_pct = metrics.get("yard_change_pct")
        if yard_change_pct is not None:
            return (f"The port's yard footprint changed by {yard_change_pct}% "
                     f"compared with the earlier image. This is an area "
                     f"measurement, not a count of vessels or trucks.")

        commodity = metrics.get("commodity")
        if commodity:
            return f"This site is monitored by satellite for {commodity} supply-corridor risk."

        return "The current satellite photo of this site."

    return "Imagery for this tile."


def _tile(site_id, label, status, status_label, tiles_by_site, kind,
          headline_metric, metrics):
    """One imagery tile. A missing image is null, never a missing key."""
    return {
        "site_id": site_id,
        "label": label,
        "status": status,
        "status_text": status_label,
        "kind": kind,
        "img": tiles_by_site.get(site_id, {}).get(kind),
        "headline_metric": headline_metric,
        "metrics": metrics,
        "analysis": _tile_analysis(kind, metrics),
    }


def _locator(points):
    """A small bounds-plus-points map inset placed beside the large tile wall.

    Padding is never zero: a scene whose sites collapse to a single point (or
    to several points at the same location) would otherwise produce a
    zero-width box with points sitting exactly on its edge rather than inside
    it, which is what every caller of this function needs to be true.
    """
    if not points:
        raise ValueError("a scene's locator needs at least one point")

    lons = [p["lon"] for p in points]
    lats = [p["lat"] for p in points]
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)

    pad_lon = max((max_lon - min_lon) * _LOCATOR_PAD_FRACTION, _LOCATOR_MIN_PAD)
    pad_lat = max((max_lat - min_lat) * _LOCATOR_PAD_FRACTION, _LOCATOR_MIN_PAD)

    return {
        "bounds": [min_lon - pad_lon, min_lat - pad_lat,
                   max_lon + pad_lon, max_lat + pad_lat],
        "points": points,
    }


def _asset_locator_points(tiles, registry):
    """One locator pin per tile, positioned at its asset's registered location."""
    return [
        {"site_id": tile["site_id"],
         "lon": registry.assets[tile["site_id"]].lon,
         "lat": registry.assets[tile["site_id"]].lat,
         "status": tile["status"]}
        for tile in tiles
    ]


def _site_locator_points(entries, registry):
    """One locator pin per use-case-2/3 entry (site or port)."""
    return [
        {"site_id": entry["site_id"],
         "lon": registry.assets[entry["site_id"]].lon,
         "lat": registry.assets[entry["site_id"]].lat,
         "status": entry["status"]}
        for entry in entries
    ]


def _uc1_all_tiles(uc1_result, registry, tiles_by_site):
    """Every monitored asset, worst corridor exposure first, uncapped.

    Corridors carry the score; assets inherit it. A corridor entry whose id
    has no matching `Corridor` in the registry is skipped rather than
    crashing, and any asset that maps to no corridor at all -- including
    every asset when the registry has none -- falls back to 'clear' rather
    than being dropped from the wall entirely: absence of corridor data is
    not evidence of safety, it just means nothing to say yet.
    """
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
        label = entry["status_text"] if entry else status_text("clear")
        headline = entry["var_label"] if entry else "No corridor exposure"
        tiles.append(_tile(
            asset.id, asset.name, status, label, tiles_by_site,
            "optical_after", headline,
            {"commodity": asset.commodity, "asset_type": asset.asset_type},
        ))

    order = {"high": 0, "medium": 1, "clear": 2}
    # Status first, then asset id as a deterministic tiebreak -- two assets at
    # the same status must not reorder from run to run depending on dict
    # iteration order.
    tiles.sort(key=lambda t: (order[t["status"]], t["site_id"]))
    return tiles


def _uc2_site_metrics(site):
    return {"review_priority": site["review_priority"],
            "growth_pct": site["growth_pct"],
            "excursion_pct": site["excursion_pct"],
            "excursion_note": site["excursion_note"]}


# Optical-after and classification lead the list -- together they are the
# pair the uc2 wall display leads with (see _uc2_pairs and the overview's
# panel 2, which both take the first two of this list), with before/SAR/change
# following as tiles that stay reachable (schema and lightbox) without
# competing for wall space.
UC2_KIND_LABELS = (
    ("optical_after", "optical after"),
    ("classification", "land-cover classification"),
    ("optical_before", "optical before"),
    ("sar", "SAR"),
    ("change", "changed areas"),
)

# Screen-space cap, not a data cap (same pattern as use case 1's 8-tile grid
# cap): a paired panel -- header, two images, a legend, a caption, and a
# "more imagery" row -- is a much taller unit than a single tile, and the
# kpi rail above it already claims a large share of a 1920x1080 frame's
# vertical budget. Three panels in a single row (wall/styles.css's
# .pairs-grid) is the count that lets every panel take the *full* height
# left over, the same "single row, no row-splitting" shape use case 1's
# 8-tile grid already relies on for legibility -- a 2x2 arrangement of four
# was tried first and rejected: splitting the same vertical budget into two
# rows roughly halved each panel's height, which starved the images (the
# entire point of the redesign) down to a sliver to make room for the
# header/legend/caption/more-imagery text stacked above and below them. The
# other sites are never dropped from the wall's informational surface:
# uc2_result["sites"] (all of them) still back the locator pins, the "Sites
# for review" watchlist rail, and the KPI count -- see _uc2_coverage_note,
# which states the cap in the UI rather than truncating silently.
UC2_PAIR_COUNT = 3

LEGEND_PROXY_NOTE = (
    "TerraMind classifies land cover only -- it has no category for mines, "
    "stockpiles, or vessels. Bare ground, built area, and scrub (shown below "
    "where present) stand in as a visual proxy for cleared or disturbed "
    "ground, not a detection of mining activity. TerraMind also emits a "
    "Snow/Ice class; every site on this wall is equatorial lowland "
    "Indonesia, where snow and ice are physically impossible, so this wall "
    "reads that class as bright bare surface -- spoil, exposed rock, or "
    "cloud -- instead. It may include cloud rather than ground, so a "
    "heavily clouded scene can overstate disturbance."
)


def _uc2_coverage_note(shown, total):
    if shown >= total:
        return f"Showing all {total} monitored sites, worst first by review priority."
    return (f"Showing the {shown} highest-priority sites of {total} "
             f"monitored, ranked by review priority -- see the site list for "
             f"the rest.")


def _legend_entries(class_ids):
    """Legend rows for a set of class ids, in TerraMind's own vocabulary.

    Colour comes from render_tiles.LULC_PALETTE -- the same palette the
    classification PNG was actually painted with, so the legend can never
    show a colour the image itself does not use.
    """
    return [
        {"class_id": class_id, "name": LULC_CLASSES[class_id],
         "color": "#%02x%02x%02x" % LULC_PALETTE[class_id]}
        for class_id in class_ids
    ]


def _uc2_tiles(uc2_result, tiles_by_site):
    """Five kinds per site -- optical after, its classification, optical
    before, SAR, and the change overlay (see UC2_KIND_LABELS)."""
    tiles = []
    for site in uc2_result["sites"]:
        metrics = _uc2_site_metrics(site)
        for kind, label_suffix in UC2_KIND_LABELS:
            tiles.append(_tile(
                site["site_id"], f"{site['name']} - {label_suffix}",
                site["status"], site["status_text"], tiles_by_site, kind,
                f"{site['changed_ha']} ha changed", metrics,
            ))
    return tiles


def _uc2_pairs(uc2_result, tiles_by_site, legend_by_site):
    """The top `UC2_PAIR_COUNT` sites as satellite/classification pairs.

    This -- not the full `_uc2_tiles` list -- is what the uc2 scene puts on
    the wall: one panel per site, satellite photo beside the model's
    land-cover classification of that same scene, sized to stay legible at
    3-8 metres instead of the 36-tile grid this redesign replaces.
    Before/SAR/change stay reachable per site via `more_tiles`, which omits
    any kind this site has no image for rather than offering a dead thumbnail.
    """
    pairs = []
    for site in uc2_result["sites"][:UC2_PAIR_COUNT]:
        site_id = site["site_id"]
        metrics = _uc2_site_metrics(site)

        def make(kind, label_suffix):
            return _tile(site_id, f"{site['name']} - {label_suffix}",
                         site["status"], site["status_text"], tiles_by_site,
                         kind, f"{site['changed_ha']} ha changed", metrics)

        satellite_tile = make("optical_after", "optical after")
        classification_tile = make("classification", "land-cover classification")
        more_tiles = [
            make(kind, label_suffix)
            for kind, label_suffix in (("optical_before", "optical before"),
                                       ("sar", "SAR"),
                                       ("change", "changed areas"))
            if tiles_by_site.get(site_id, {}).get(kind) is not None
        ]

        pairs.append({
            "site_id": site_id,
            "name": site["name"],
            "status": site["status"],
            "status_text": site["status_text"],
            "caption": satellite_tile["analysis"],
            "satellite_tile": satellite_tile,
            "classification_tile": classification_tile,
            "legend": _legend_entries(legend_by_site.get(site_id, [])),
            "more_tiles": more_tiles,
        })
    return pairs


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


def _overview_scene(uc1_result, uc2_result, uc3_result, uc1_tiles, uc2_tiles,
                     uc3_tiles, locator):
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
        "locator": locator,
    }


def build_scene_set(registry, uc1_result, uc2_result, uc3_result, tiles_by_site,
                     legend_by_site=None):
    """The four scenes and their combined headline for one scenario state.

    Called once for the baseline and once per scenario variant. Use cases 1
    and 3 both read the hazard layer (corridor exposure and a port's coastal
    susceptibility respectively), so callers pass a freshly-scored
    `uc3_result` per scenario; use case 2 has no hazard dependency, so
    callers reuse the same `uc2_result` across every call.

    Use case 1's tile *grid* is capped at eight (screen space, not data): the
    full, uncapped list still backs the locator pins and the registry-wide
    KPI counts, so no site silently disappears from the wall's informational
    surface even when it drops out of the visual grid. Use case 2's paired
    panels (see UC2_PAIR_COUNT) follow the same pattern.

    `legend_by_site` maps a site id to the list of land-cover class ids
    actually present in its classification (core.lulc.classes_present) --
    optional and defaulted to `{}` so callers that never populate a uc2 pair's
    legend (e.g. existing tests) do not have to thread a new required
    argument through every call site.
    """
    legend_by_site = legend_by_site or {}
    uc1_all_tiles = _uc1_all_tiles(uc1_result, registry, tiles_by_site)
    uc1_tiles = uc1_all_tiles[:8]
    uc2_tiles = _uc2_tiles(uc2_result, tiles_by_site)
    uc2_pairs = _uc2_pairs(uc2_result, tiles_by_site, legend_by_site)
    uc3_tiles = _uc3_tiles(uc3_result, tiles_by_site)

    uc1_locator = _locator(_asset_locator_points(uc1_all_tiles, registry))
    uc2_locator = _locator(_site_locator_points(uc2_result["sites"], registry))
    uc3_locator = _locator(_site_locator_points(uc3_result["ports"], registry))
    # The overview surveys the whole registry footprint, same as use case 1.
    overview_locator = _locator(_asset_locator_points(uc1_all_tiles, registry))

    total = aggregate([uc1_result["var_usd"], uc2_result["var_usd"],
                       uc3_result["var_usd"]])

    scenes = [
        _overview_scene(uc1_result, uc2_result, uc3_result,
                        uc1_tiles, uc2_tiles, uc3_tiles, overview_locator),
        {
            "id": "uc1_disaster_corridor",
            "title": "Disaster Corridor Early Warning",
            "subtitle": "Supply corridor exposure and disruption assessment",
            "kpis": [
                {"label": "Value better protected", "value": uc1_result["var_label"],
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
            "locator": uc1_locator,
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
            "locator": uc2_locator,
            "pairs": uc2_pairs,
            "coverage_note": _uc2_coverage_note(len(uc2_pairs), len(uc2_result["sites"])),
            "legend_note": LEGEND_PROXY_NOTE,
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
            "locator": uc3_locator,
        },
    ]

    return {
        "headline": {"total_var_usd": [total[0], total[1]],
                     "total_var_label": format_range(total),
                     "scope_label": f"across {len(registry.assets)} monitored sites"},
        "scenes": scenes,
    }


def build(registry, baseline, built_at, variants=()):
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
        # economics.yaml states it is "displayed verbatim in the wall's
        # Assumptions panel" -- the parsed dict above cannot do that on its
        # own, since parsing throws every comment away. This is the raw file
        # text, comments included, that the Assumptions panel actually renders.
        "assumptions_text": registry.economics_text,
        "headline": baseline["headline"],
        "scenes": baseline["scenes"],
    }
