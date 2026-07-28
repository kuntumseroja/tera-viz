import copy

import jsonschema
import pytest

from dsi_command_center.core.models import Asset, Corridor, Registry, Scenario
from dsi_command_center.core.status import status_text
from dsi_command_center.pipeline import build_scenes

ECONOMICS = {"stale_after_hours": 36, "protection_uplift": [0.15, 0.30]}
ECONOMICS_TEXT = "# protection_uplift is sourced in this comment.\n" \
    "protection_uplift: [0.15, 0.30]\n"
BUILT_AT = "2026-07-27T06:00:00+07:00"


def _asset(asset_id, commodity="coal", asset_type="mine", lon=100.0, lat=0.0):
    return Asset(id=asset_id, name=asset_id.replace("_", " ").title(),
                 commodity=commodity, asset_type=asset_type, lon=lon, lat=lat,
                 throughput_tpd=1000.0, source="test",
                 geometry={"type": "Polygon", "coordinates": [[
                     [lon - 0.1, lat - 0.1], [lon + 0.1, lat - 0.1],
                     [lon + 0.1, lat + 0.1], [lon - 0.1, lat + 0.1],
                     [lon - 0.1, lat - 0.1]]]})


def _registry(corridors=None):
    scenario = Scenario(id="barito_flood", name="Barito Basin Flood",
                        hazard_type="flood", band="high", window="2026-02",
                        geometry={"type": "Polygon", "coordinates": [[
                            [114.0, -4.0], [116.0, -4.0], [116.0, -2.0],
                            [114.0, -2.0], [114.0, -4.0]]]})
    return Registry(
        assets={a.id: a for a in [_asset("mine_a"), _asset("port_a", asset_type="port")]},
        corridors=corridors if corridors is not None else {},
        hazards=[], scenarios={"barito_flood": scenario},
        economics=ECONOMICS, hash="abc123def456",
        economics_text=ECONOMICS_TEXT)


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
               "excursion_note": "Boundary excursion caveat.",
               "stress_pct": 2.0, "review_priority": 71.0, "status": "high",
               "status_text": "High exposure", "var_usd": [4e8, 9e8],
               "var_label": "USD 0.4-0.9B"}],
    "total_changed_ha": 412.0, "sites_for_review": 1,
    "var_usd": [4e8, 9e8], "var_label": "USD 0.4-0.9B",
}
UC3 = {
    "ports": [{"site_id": "port_a", "name": "Port A", "commodity": "coal",
               "bottleneck_score": 30.0, "status": "clear", "status_text": "Baseline",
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
               "change": "tiles/mine_a_change.png",
               "classification": "tiles/mine_a_classification.png"},
    "port_a": {"optical_after": "tiles/port_a_optical_after.png"},
}

LEGEND_BY_SITE = {"mine_a": {1: 0.2, 7: 0.5, 8: 0.3}}  # Water, Built Area, Bare Ground


def _scene_set(registry, tiles_by_site=TILES, uc1_result=UC1,
               legend_by_site=LEGEND_BY_SITE):
    return build_scenes.build_scene_set(
        registry, uc1_result, UC2, UC3, tiles_by_site,
        legend_by_site=legend_by_site)


def _build(tiles_by_site=TILES, variants=(), legend_by_site=LEGEND_BY_SITE):
    registry = _registry()
    return build_scenes.build(
        registry, _scene_set(registry, tiles_by_site, legend_by_site=legend_by_site),
        BUILT_AT, variants=variants)


def test_payload_validates_against_the_schema():
    build_scenes.validate(_build())


def test_all_four_scenes_are_present_and_ordered():
    assert [s["id"] for s in _build()["scenes"]] == build_scenes.SCENE_IDS


def test_headline_total_is_the_sum_of_the_three_use_case_ranges():
    payload = _build()
    assert payload["headline"]["total_var_usd"] == pytest.approx(
        [8e8 + 4e8 + 6e8, 1.5e9 + 9e8 + 1.2e9])


def test_headline_scope_label_reflects_the_real_registry_asset_count():
    """The headline must say how many sites its figure covers, derived from
    the registry itself -- not a hardcoded number -- so the label stays true
    if the registry grows or shrinks."""
    registry = _registry()
    assert len(registry.assets) == 2
    payload = _build()
    assert payload["headline"]["scope_label"] == "across 2 monitored sites"

    bigger_registry = _registry(corridors={})
    bigger_registry.assets["mine_extra"] = _asset("mine_extra", lon=101.0)
    scene_set = build_scenes.build_scene_set(
        bigger_registry, UC1, UC2, UC3, TILES)
    assert scene_set["headline"]["scope_label"] == "across 3 monitored sites"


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


def test_assumptions_text_ships_the_raw_file_verbatim():
    """economics.yaml says it is 'displayed verbatim in the wall's Assumptions
    panel' -- the parsed dict alone cannot do that, since parsing throws every
    comment away. assumptions_text is what actually gets rendered there, so it
    must carry the comments (the uplift's provenance) through untouched."""
    payload = _build()
    assert payload["assumptions_text"] == ECONOMICS_TEXT
    assert "sourced in this comment" in payload["assumptions_text"]


def test_uc1_kpi_label_matches_its_sibling_use_cases():
    """corridor_var's output is protected value (it is multiplied by
    protection_uplift and events_per_year), the same quantity use cases 2 and
    3 label 'Value better protected' -- so use case 1 must use the identical
    label, not 'Exposed value', which names a different, larger quantity."""
    scenes = {s["id"]: s for s in _build()["scenes"]}
    uc1_kpi_labels = [k["label"] for k in scenes["uc1_disaster_corridor"]["kpis"]]
    assert "Value better protected" in uc1_kpi_labels
    assert "Exposed value" not in uc1_kpi_labels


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
    """The wall does no computing, so anything it can show must ship in the file."""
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


def test_validate_rejects_a_tile_with_a_missing_img_key():
    """img must always be present -- null for missing imagery, never absent."""
    payload = _build()
    del payload["scenes"][1]["tiles"][0]["img"]
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)


def test_validate_rejects_a_watchlist_row_with_an_out_of_vocabulary_status():
    """renderers.js reads row.status straight into a status__dot--<status>
    CSS class name (wall/renderers.js). Renaming a field or shipping a status
    outside the three-value vocabulary must fail validation loudly, not render
    a blank row or an invisible dot."""
    # build_scene_set carries uc1_result["corridors"] through by reference
    # (not a copy), so a plain _build() call here would mutate the shared
    # module-level UC1 fixture and bleed into later tests.
    payload = copy.deepcopy(_build())
    payload["scenes"][1]["corridors"][0]["status"] = "critical"
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)


def test_validate_rejects_a_watchlist_row_missing_the_fields_the_wall_reads():
    """wall/renderers.js's watchlist rail reads row.name, row.status_text, and
    row.var_label off every corridor/site/port entry -- the bare {"type":
    "array"} schema used to let any of those go missing without a validation
    error."""
    payload = copy.deepcopy(_build())
    del payload["scenes"][2]["sites"][0]["var_label"]
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)


def test_every_scene_has_a_locator_with_points_inside_its_bounds():
    for scene in _build()["scenes"]:
        locator = scene["locator"]
        min_lon, min_lat, max_lon, max_lat = locator["bounds"]
        assert locator["points"]
        for point in locator["points"]:
            assert min_lon < point["lon"] < max_lon
            assert min_lat < point["lat"] < max_lat
            assert point["status"] in {"high", "medium", "clear"}


def test_uc1_tiles_tag_assets_by_their_corridors_exposure_and_untagged_assets_are_clear():
    """An asset inside a scored corridor inherits that corridor's status; one
    that belongs to no corridor falls back to clear/Baseline rather than
    crashing or being silently omitted."""
    registry = _registry(corridors={
        "c1": Corridor(id="c1", name="Barito Barge", commodity="coal",
                       asset_ids=["mine_a"], segments=[]),
    })

    scene_set = build_scenes.build_scene_set(registry, UC1, UC2, UC3, TILES)
    uc1_scene = scene_set["scenes"][1]
    tiles_by_id = {t["site_id"]: t for t in uc1_scene["tiles"]}

    assert tiles_by_id["mine_a"]["status"] == "high"
    assert tiles_by_id["mine_a"]["status_text"] == "High exposure"
    assert tiles_by_id["port_a"]["status"] == "clear"
    assert tiles_by_id["port_a"]["status_text"] == status_text("clear")


def test_uc1_tile_grid_cap_does_not_hide_sites_from_the_locator():
    """The 8-tile grid is a screen-space cap, not a data cap: every asset must
    still show up in the locator (and stay counted in the KPI), even when the
    display grid itself only has room for the worst eight."""
    many_assets = {f"mine_{i}": _asset(f"mine_{i}", lon=100.0 + i * 0.05)
                   for i in range(12)}
    many_assets["mine_a"] = _asset("mine_a")
    many_assets["port_a"] = _asset("port_a", asset_type="port")
    registry = Registry(assets=many_assets, corridors={}, hazards=[],
                         scenarios={}, economics=ECONOMICS, hash="manyassets")

    scene_set = build_scenes.build_scene_set(registry, UC1, UC2, UC3, {})
    uc1_scene = scene_set["scenes"][1]

    assert len(uc1_scene["tiles"]) == 8
    assert len(uc1_scene["locator"]["points"]) == len(many_assets)


def test_overview_and_variant_scenes_all_carry_their_own_locator():
    registry = _registry()
    variant_set = build_scenes.build_scene_set(registry, UC1, UC2, UC3, TILES)
    payload = _build(variants=[(registry.scenarios["barito_flood"], variant_set)])

    for scene in payload["scenes"]:
        assert "locator" in scene
    for scene in payload["variants"][0]["scenes"]:
        assert "locator" in scene


def test_every_tile_carries_a_non_empty_analysis():
    """The wall does no computing, so the analysis line -- like every other
    string on a tile -- must already be baked into the payload."""
    for scene in _build()["scenes"]:
        for tile in scene["tiles"]:
            assert isinstance(tile["analysis"], str)
            assert tile["analysis"].strip()


def test_uc2_analysis_differs_across_the_five_kinds_for_the_same_site():
    """One site's five tiles (before/after/classification/SAR/change) show
    different imagery for different reasons, so their captions must not be
    identical."""
    uc2_scene = _build()["scenes"][2]
    by_kind = {t["kind"]: t["analysis"] for t in uc2_scene["tiles"]
               if t["site_id"] == "mine_a"}
    assert set(by_kind) == {"optical_before", "optical_after", "sar",
                            "change", "classification"}
    assert len(set(by_kind.values())) == 5


def test_analysis_never_claims_a_mine_or_stockpile_was_detected():
    """core.lulc: TerraMind's scheme has no mining/smelter/stockpile class --
    bare ground/built area/scrub are a disturbed-footprint proxy, so no
    caption may claim the model detected a mine, smelter, or stockpile."""
    for scene in _build()["scenes"]:
        for tile in scene["tiles"]:
            lowered = tile["analysis"].lower()
            assert "detected a mine" not in lowered
            assert "detected a smelter" not in lowered
            assert "detected a stockpile" not in lowered


def test_uc3_optical_after_analysis_stays_consistent_with_the_yard_change_note():
    """yard_change_pct is an area proxy, not a vessel or truck count
    (usecases/uc3_port_bottleneck.py's YARD_CHANGE_NOTE) -- the caption must
    say so rather than implying a count."""
    uc3_scene = _build()["scenes"][3]
    tile = next(t for t in uc3_scene["tiles"] if t["site_id"] == "port_a")
    assert "5.0%" in tile["analysis"]
    assert "vessel" in tile["analysis"] or "truck" in tile["analysis"]


def test_uc1_optical_after_analysis_uses_the_asset_commodity_not_a_fabricated_growth_figure():
    """Use case 1's asset tiles carry no growth_pct/yard_change_pct metric --
    only commodity/asset_type -- so the caption must draw on those instead
    of inventing a change figure that was never measured for this asset."""
    uc1_scene = _build()["scenes"][1]
    tile = next(t for t in uc1_scene["tiles"] if t["site_id"] == "mine_a")
    assert "coal" in tile["analysis"]
    assert "%" not in tile["analysis"]


def test_validate_rejects_a_tile_missing_analysis():
    payload = _build()
    del payload["scenes"][1]["tiles"][0]["analysis"]
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)


def test_validate_rejects_a_tile_with_an_empty_analysis_string():
    payload = _build()
    payload["scenes"][1]["tiles"][0]["analysis"] = ""
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)


# ---------- Use case 2 satellite/classification pairs ----------

def _many_uc2_sites(n):
    """`n` sites, already worst-first by review_priority -- build_scene_set
    does not re-sort uc2_result["sites"], it trusts the order uc2.score()
    (or, here, the test) hands it."""
    sites = [
        {"site_id": f"site_{i}", "name": f"Site {i}", "commodity": "coal",
         "changed_ha": 10.0 + i, "growth_pct": 50.0 - i, "excursion_pct": 0.0,
         "excursion_note": "Boundary excursion caveat.", "stress_pct": 0.0,
         "review_priority": 90.0 - i, "status": "high", "status_text": "High exposure",
         "var_usd": [1e8, 2e8], "var_label": "USD 0.1-0.2B"}
        for i in range(n)
    ]
    return {"sites": sites, "total_changed_ha": sum(s["changed_ha"] for s in sites),
            "sites_for_review": n, "var_usd": [1e8, 2e8], "var_label": "USD 0.1-0.2B"}


def _many_uc2_registry(n):
    assets = {f"site_{i}": _asset(f"site_{i}", lon=100.0 + i * 0.1) for i in range(n)}
    assets["mine_a"] = _asset("mine_a")
    assets["port_a"] = _asset("port_a", asset_type="port")
    return Registry(assets=assets, corridors={}, hazards=[], scenarios={},
                     economics=ECONOMICS, hash="manyuc2")


def test_uc2_pairs_show_every_site_worst_first_uncapped():
    """This used to be a screen-space cap (UC2_PAIR_COUNT, now removed): only
    the top-3 highest review-priority sites got a pair panel, so a mature,
    stable mine ranked below an actively-expanding site never appeared on
    the wall at all. The wall is a command-center display of every
    monitored site, so every site must get a panel -- laid out in a single
    horizontal row that scrolls/auto-pans instead of hard-capping at a count
    that fits without scrolling."""
    n = 6
    registry = _many_uc2_registry(n)
    uc2_result = _many_uc2_sites(n)
    tiles_by_site = {
        f"site_{i}": {"optical_after": f"tiles/site_{i}_optical_after.png",
                      "classification": f"tiles/site_{i}_classification.png"}
        for i in range(n)
    }

    scene_set = build_scenes.build_scene_set(registry, UC1, uc2_result, UC3, tiles_by_site)
    uc2_scene = scene_set["scenes"][2]

    assert len(uc2_scene["pairs"]) == n
    assert len(uc2_scene["sites"]) == n
    assert len(uc2_scene["locator"]["points"]) == n
    # Worst-first, the same order uc2_result["sites"] already arrives in --
    # _uc2_pairs must not reorder, and must not drop anyone.
    assert [p["site_id"] for p in uc2_scene["pairs"]] == \
        [f"site_{i}" for i in range(n)]


def test_uc2_coverage_note_states_all_sites_shown_regardless_of_count():
    n = 6
    registry = _many_uc2_registry(n)
    uc2_result = _many_uc2_sites(n)
    tiles_by_site = {f"site_{i}": {"optical_after": "x", "classification": "y"}
                     for i in range(n)}

    scene_set = build_scenes.build_scene_set(registry, UC1, uc2_result, UC3, tiles_by_site)
    note = scene_set["scenes"][2]["coverage_note"]

    assert str(n) in note
    assert "all" in note.lower()
    assert "highest-priority" not in note


def test_uc2_coverage_note_says_all_sites_shown_when_the_count_is_not_exceeded():
    payload = _build()
    note = payload["scenes"][2]["coverage_note"]
    assert "all 1" in note
    assert "highest-priority" not in note


def test_uc2_pair_legend_lists_only_the_classes_present_at_that_site():
    """LEGEND_BY_SITE says mine_a's classification contains water (1), built
    area (7), and bare ground (8) -- not all ten TerraMind classes."""
    payload = _build()
    pair = payload["scenes"][2]["pairs"][0]

    assert {entry["class_id"] for entry in pair["legend"]} == {1, 7, 8}
    names = {entry["name"] for entry in pair["legend"]}
    assert names == {"Water", "Built Area", "Bare Ground"}
    for entry in pair["legend"]:
        assert entry["color"].startswith("#")
        assert len(entry["color"]) == 7


def test_uc2_pair_legend_carries_each_class_share_of_the_scene():
    """LEGEND_BY_SITE gives mine_a shares 0.2/0.5/0.3 (water/built/bare) --
    the wall must show how much of the scene each class covers, not just
    that it is present."""
    payload = _build()
    pair = payload["scenes"][2]["pairs"][0]
    by_id = {entry["class_id"]: entry["share_label"] for entry in pair["legend"]}
    assert by_id == {1: "20%", 7: "50%", 8: "30%"}


def test_uc2_pair_legend_share_of_less_than_half_a_percent_reads_as_under_one_percent():
    """A present class that rounds to 0% would read as "not here", directly
    contradicting its own legend row -- "<1%" stays honest about both facts
    at once: present, but below this display's percent-point resolution."""
    registry = _registry()
    legend_by_site = {"mine_a": {1: 0.997, 7: 0.003}}
    scene_set = build_scenes.build_scene_set(
        registry, UC1, UC2, UC3, TILES, legend_by_site=legend_by_site)
    pair = scene_set["scenes"][2]["pairs"][0]
    by_id = {entry["class_id"]: entry["share_label"] for entry in pair["legend"]}
    assert by_id == {1: "100%", 7: "<1%"}


def test_uc2_classification_tile_carries_the_same_legend_as_its_pair():
    """The lightbox shows a tile in isolation (app.js openLightbox), so the
    per-class breakdown the pair panel shows must also travel with the
    classification tile itself, not just live on the pair wrapper."""
    payload = _build()
    pair = payload["scenes"][2]["pairs"][0]
    assert pair["classification_tile"]["legend"] == pair["legend"]
    assert "legend" not in pair["satellite_tile"]


def test_uc2_legend_note_states_the_land_cover_versus_mining_caveat():
    """The client's ask: 'the legend must not let someone read the model
    found a mine' -- so the note stating the disturbance-proxy substitution
    must ship alongside the legend it explains."""
    payload = _build()
    note = payload["scenes"][2]["legend_note"]
    assert "mine" in note.lower()
    assert "land cover" in note.lower()


def test_uc2_pair_caption_states_the_change_in_plain_language_with_the_number():
    payload = _build()
    pair = payload["scenes"][2]["pairs"][0]
    # UC2 fixture's mine_a has growth_pct == 22.0.
    assert "22.0%" in pair["caption"]
    assert "disturbed-footprint" not in pair["caption"]
    assert pair["caption"] == pair["satellite_tile"]["analysis"]


def test_uc2_pair_more_tiles_carries_before_sar_and_change_but_not_the_pair_kinds():
    payload = _build()
    pair = payload["scenes"][2]["pairs"][0]
    kinds = {t["kind"] for t in pair["more_tiles"]}
    assert kinds == {"optical_before", "sar", "change"}


def test_uc2_pair_more_tiles_omits_a_kind_with_no_image_for_that_site():
    registry = _registry()
    tiles_by_site = dict(TILES)
    tiles_by_site["mine_a"] = {k: v for k, v in TILES["mine_a"].items() if k != "sar"}

    scene_set = build_scenes.build_scene_set(
        registry, UC1, UC2, UC3, tiles_by_site, legend_by_site=LEGEND_BY_SITE)
    pair = scene_set["scenes"][2]["pairs"][0]

    kinds = {t["kind"] for t in pair["more_tiles"]}
    assert kinds == {"optical_before", "change"}
    assert "sar" not in kinds


def test_uc2_pairs_validate_against_the_schema():
    build_scenes.validate(_build())


def test_validate_rejects_a_pair_missing_its_legend():
    payload = _build()
    del payload["scenes"][2]["pairs"][0]["legend"]
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)


def test_validate_rejects_a_legend_entry_with_a_malformed_color():
    payload = _build()
    payload["scenes"][2]["pairs"][0]["legend"][0]["color"] = "not-a-hex-color"
    with pytest.raises(jsonschema.ValidationError):
        build_scenes.validate(payload)


# ---------- Acquisition dates ----------

DATES_BY_SITE = {"mine_a": {"t0": "2023-08-15", "t1": "2026-06-03", "sar": "2026-06-01"},
                  "port_a": {"t0": None, "t1": "2026-05-20", "sar": "2026-05-19"}}


def test_every_tile_carries_a_date_key_even_when_it_is_unknown():
    """date is required by the schema (null, never absent) so a caller can
    always tell "this wasn't computed" apart from "this is genuinely
    unknown"."""
    for scene in _build()["scenes"]:
        for tile in scene["tiles"]:
            assert "date" in tile


def test_tile_dates_default_to_none_when_no_dates_by_site_is_supplied():
    payload = _build()
    for scene in payload["scenes"]:
        for tile in scene["tiles"]:
            assert tile["date"] is None


def test_optical_before_and_optical_after_take_the_t0_and_t1_dates_respectively():
    registry = _registry()
    scene_set = build_scenes.build_scene_set(
        registry, UC1, UC2, UC3, TILES, legend_by_site=LEGEND_BY_SITE,
        dates_by_site=DATES_BY_SITE)
    uc2_tiles = scene_set["scenes"][2]["tiles"]
    by_kind = {t["kind"]: t["date"] for t in uc2_tiles if t["site_id"] == "mine_a"}

    assert by_kind["optical_before"] == "2023-08-15"
    assert by_kind["optical_after"] == "2026-06-03"
    assert by_kind["classification"] == "2026-06-03"
    assert by_kind["change"] == "2026-06-03"
    assert by_kind["sar"] == "2026-06-01"


def test_uc1_and_uc3_optical_after_tiles_take_the_t1_date():
    registry = _registry()
    scene_set = build_scenes.build_scene_set(
        registry, UC1, UC2, UC3, TILES, legend_by_site=LEGEND_BY_SITE,
        dates_by_site=DATES_BY_SITE)

    uc1_tile = next(t for t in scene_set["scenes"][1]["tiles"] if t["site_id"] == "mine_a")
    assert uc1_tile["date"] == "2026-06-03"

    uc3_tile = next(t for t in scene_set["scenes"][3]["tiles"] if t["site_id"] == "port_a")
    assert uc3_tile["date"] == "2026-05-20"


def test_uc2_pair_carries_baseline_and_current_dates_for_its_site():
    registry = _registry()
    scene_set = build_scenes.build_scene_set(
        registry, UC1, UC2, UC3, TILES, legend_by_site=LEGEND_BY_SITE,
        dates_by_site=DATES_BY_SITE)
    pair = scene_set["scenes"][2]["pairs"][0]

    assert pair["t0_date"] == "2023-08-15"
    assert pair["t1_date"] == "2026-06-03"


def test_uc2_pair_dates_are_null_not_missing_when_a_site_has_no_entry():
    payload = _build()
    pair = payload["scenes"][2]["pairs"][0]
    assert pair["t0_date"] is None
    assert pair["t1_date"] is None


def test_dates_by_site_payload_validates_against_the_schema():
    registry = _registry()
    scene_set = build_scenes.build_scene_set(
        registry, UC1, UC2, UC3, TILES, legend_by_site=LEGEND_BY_SITE,
        dates_by_site=DATES_BY_SITE)
    payload = build_scenes.build(registry, scene_set, BUILT_AT)
    build_scenes.validate(payload)
