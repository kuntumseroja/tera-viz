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
                # Short enough to clear in full inside the uc2 pair panel's
                # caption (.pair__caption, 3-line clamp at the 20px body
                # floor and the panel's ~20rem width floor) -- the longer
                # "compared with the earlier satellite image" phrasing this
                # replaced needed a 4th line to finish, which is what was
                # truncating the growth figure itself off the wall (see the
                # command-center wall bug report). "vs." keeps the same
                # earlier-image comparison in a third of the words.
                return (f"Cleared, built-up, or bare ground grew "
                        f"{growth_pct}% vs. the earlier image.")
            return ("Cleared, built-up, or bare ground has not grown "
                     "vs. the earlier image.")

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


def _date_for_kind(kind, dates):
    """Which of a site's t0/t1/sar acquisition dates (see
    pipeline.build._acquisition_dates) belongs to a given tile `kind`.

    "classification" and "change" both depict the current (t1) scene --
    classification colours lulc_t1, and change is the t1 image with a mask
    overlaid on top of it -- so both take the t1 date, same as optical_after.
    """
    dates = dates or {}
    if kind == "optical_before":
        return dates.get("t0")
    if kind == "sar":
        return dates.get("sar")
    if kind in ("optical_after", "classification", "change"):
        return dates.get("t1")
    return None


def _tile(site_id, label, status, status_label, tiles_by_site, kind,
          headline_metric, metrics, date=None):
    """One imagery tile. A missing image is null, never a missing key.

    `date` is the underlying scene's real acquisition date (an ISO
    "YYYY-MM-DD" string), or null when it is genuinely unknown -- either no
    real imagery backs this tile (synthetic mode) or the tile was fetched
    before geo_core started tagging scenes with their capture date. Null here
    means "unknown", the same honest absence `img` already uses for missing
    imagery -- never a guessed or fabricated date.
    """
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
        "date": date,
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


def _uc1_all_tiles(uc1_result, registry, tiles_by_site, dates_by_site=None):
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

    dates_by_site = dates_by_site or {}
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
            date=_date_for_kind("optical_after", dates_by_site.get(asset.id)),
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


def _uc2_coverage_note(total):
    """Every uc2 site now reaches the pairs row (see `_uc2_pairs`), so this
    only ever states coverage, never a cut -- there is no shorter-list
    branch left to fall into, unlike the truncating "top N of M" note this
    replaced."""
    return f"Showing all {total} monitored sites, worst first by review priority."


def _share_label(share):
    """Format one class's scene share for a wall read at 3-8 metres.

    Whole percentages only -- a decimal place is precision this display
    cannot use from that distance. Rounding a real, sub-0.5%-share class
    straight down to "0%" would read as "not present", contradicting the
    fact that it has its own legend row precisely because it IS present
    (see core.lulc.class_shares, which never includes a class with a zero
    pixel count); "<1%" keeps that row honest about being below the
    display's rounding resolution instead of silently misreporting it as
    absent. Every other class rounds normally, so the visible percentages
    still sum to (approximately) the same total a viewer would expect,
    give or take normal rounding -- the "<1%" rows are the only ones that
    do not contribute a number to that sum, which is what keeps the sum
    from reading as short of 100%.
    """
    pct = share * 100
    rounded = round(pct)
    if rounded == 0 and pct > 0:
        return "<1%"
    return f"{rounded}%"


def _legend_entries(shares):
    """Legend rows for one site's class-share map (core.lulc.class_shares),
    in TerraMind's own vocabulary, sorted by class id for a stable order.

    Colour comes from render_tiles.LULC_PALETTE -- the same palette the
    classification PNG was actually painted with, so the legend can never
    show a colour the image itself does not use.
    """
    return [
        {"class_id": class_id, "name": LULC_CLASSES[class_id],
         "color": "#%02x%02x%02x" % LULC_PALETTE[class_id],
         "share_label": _share_label(share)}
        for class_id, share in sorted(shares.items())
    ]


def _uc2_tiles(uc2_result, tiles_by_site, dates_by_site=None):
    """Five kinds per site -- optical after, its classification, optical
    before, SAR, and the change overlay (see UC2_KIND_LABELS)."""
    dates_by_site = dates_by_site or {}
    tiles = []
    for site in uc2_result["sites"]:
        metrics = _uc2_site_metrics(site)
        site_dates = dates_by_site.get(site["site_id"])
        for kind, label_suffix in UC2_KIND_LABELS:
            tiles.append(_tile(
                site["site_id"], f"{site['name']} - {label_suffix}",
                site["status"], site["status_text"], tiles_by_site, kind,
                f"{site['changed_ha']} ha changed", metrics,
                date=_date_for_kind(kind, site_dates),
            ))
    return tiles


def _uc2_pairs(uc2_result, tiles_by_site, legend_by_site, dates_by_site=None):
    """Every uc2 site, worst-first, as a satellite/classification pair panel.

    This -- not the full `_uc2_tiles` list -- is what the uc2 scene puts on
    the wall: one panel per site, satellite photo beside the model's
    land-cover classification of that same scene, sized to stay legible at
    3-8 metres instead of the 36-tile grid this redesign replaces.
    Before/SAR/change stay reachable per site via `more_tiles`, which omits
    any kind this site has no image for rather than offering a dead thumbnail.

    Every site gets a panel -- there used to be a screen-space cap here
    (UC2_PAIR_COUNT, since removed) that showed only the top-3 highest
    review-priority sites. That hid the two mature mines (Adaro, Bukit
    Asam) every single build, since a large, stable footprint correctly
    ranks below an actively-expanding one (Pelalawan, IMIP Morowali) in
    review priority -- and this is a command-center display meant to show
    every monitored site, not just the ones currently changing fastest.
    `uc2_result["sites"]` already arrives worst-first (see
    uc2_landuse_change.score), so no re-sorting happens here; the panels
    simply flow into a single horizontal row (wall/styles.css's
    `.pairs-grid`) that scrolls and auto-pans instead of hard-capping at a
    count that fits one screen without scrolling -- the same
    horizontal-overflow pattern use case 1's tile wall already relies on
    (see app.js's startHorizontalPan, shared across both).
    """
    dates_by_site = dates_by_site or {}
    pairs = []
    for site in uc2_result["sites"]:
        site_id = site["site_id"]
        metrics = _uc2_site_metrics(site)
        site_dates = dates_by_site.get(site_id)

        def make(kind, label_suffix):
            return _tile(site_id, f"{site['name']} - {label_suffix}",
                         site["status"], site["status_text"], tiles_by_site,
                         kind, f"{site['changed_ha']} ha changed", metrics,
                         date=_date_for_kind(kind, site_dates))

        satellite_tile = make("optical_after", "optical after")
        classification_tile = make("classification", "land-cover classification")
        more_tiles = [
            make(kind, label_suffix)
            for kind, label_suffix in (("optical_before", "optical before"),
                                       ("sar", "SAR"),
                                       ("change", "changed areas"))
            if tiles_by_site.get(site_id, {}).get(kind) is not None
        ]

        # One legend, computed once, shown in two places: the pair panel
        # (below both images) and the lightbox (the classification tile's
        # detail view -- see app.js's openLightbox/renderLightboxLegend and
        # wall_schema.json's optional tile.legend). The classification tile
        # is the one image the per-class share breakdown actually describes.
        legend_entries = _legend_entries(legend_by_site.get(site_id, {}))
        classification_tile["legend"] = legend_entries

        pairs.append({
            "site_id": site_id,
            "name": site["name"],
            "status": site["status"],
            "status_text": site["status_text"],
            "caption": satellite_tile["analysis"],
            "satellite_tile": satellite_tile,
            "classification_tile": classification_tile,
            # The baseline and current dates for this site, surfaced on the
            # pair panel itself (not just behind a lightbox click) since the
            # whole point of this panel is a before/after comparison -- a
            # viewer must be able to tell how far apart "before" and "after"
            # actually are. Null (never a guess) when genuinely unknown; see
            # _tile's docstring for why that can happen.
            "t0_date": _date_for_kind("optical_before", site_dates),
            "t1_date": _date_for_kind("optical_after", site_dates),
            "legend": legend_entries,
            "more_tiles": more_tiles,
        })
    return pairs


def _uc3_tiles(uc3_result, tiles_by_site, dates_by_site=None):
    dates_by_site = dates_by_site or {}
    return [
        _tile(port["site_id"], port["name"], port["status"], port["status_text"],
              tiles_by_site, "optical_after",
              f"{port['days_to_clear']} d to clear",
              {"bottleneck_score": port["bottleneck_score"],
               "yard_change_pct": port["yard_change_pct"],
               "yard_change_note": port["yard_change_note"],
               "coastal_flood_pct": port["coastal_flood_pct"],
               "access_exposure": port["access_exposure"],
               "queue_note": port["queue_note"]},
              date=_date_for_kind("optical_after", dates_by_site.get(port["site_id"])))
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
                     legend_by_site=None, dates_by_site=None):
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
    panels (see `_uc2_pairs`) instead show every site uncapped, one per
    panel, in a single horizontal row that scrolls and auto-pans -- there is
    no vertical grid to overflow, so no screen-space cap is needed there.

    `legend_by_site` maps a site id to that site's per-class share of its
    classification (core.lulc.class_shares: class id -> fraction of the
    scene, summing to 1.0 over the classes actually present) -- optional and
    defaulted to `{}` so callers that never populate a uc2 pair's legend
    (e.g. existing tests) do not have to thread a new required argument
    through every call site.

    `dates_by_site` maps a site id to its t0/t1/sar acquisition dates (see
    pipeline.build._acquisition_dates) -- optional and defaulted to `{}` for
    the same reason: synthetic builds and existing tests have no real capture
    dates to report, and every tile's `date` field already tolerates that
    (see `_tile`), rendering as "unknown" rather than requiring one.
    """
    legend_by_site = legend_by_site or {}
    dates_by_site = dates_by_site or {}
    uc1_all_tiles = _uc1_all_tiles(uc1_result, registry, tiles_by_site, dates_by_site)
    uc1_tiles = uc1_all_tiles[:8]
    uc2_tiles = _uc2_tiles(uc2_result, tiles_by_site, dates_by_site)
    uc2_pairs = _uc2_pairs(uc2_result, tiles_by_site, legend_by_site, dates_by_site)
    uc3_tiles = _uc3_tiles(uc3_result, tiles_by_site, dates_by_site)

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
            "coverage_note": _uc2_coverage_note(len(uc2_result["sites"])),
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


def build(registry, baseline, built_at, variants=(), imagery_source="synthetic"):
    """Assemble the complete wall payload from a baseline scene set and variants.

    `baseline` and each entry's scene set come from `build_scene_set`. Shipping
    every scenario in one payload is what lets the wall switch between them
    instantly -- it does no computing, so anything it can show must already be
    in the file.

    `imagery_source` records how the tiles in this payload were produced --
    "real" for fetched Sentinel imagery classified by TerraMind, "synthetic"
    for the deterministic rasters in pipeline.synthetic -- so a viewer (and a
    test) can tell which one they are looking at without guessing from the
    build command that made it.
    """
    if imagery_source not in ("real", "synthetic"):
        raise ValueError(
            f"imagery_source must be 'real' or 'synthetic', got {imagery_source!r}")
    return {
        "built_at": built_at,
        "registry_hash": registry.hash,
        "imagery_source": imagery_source,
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
