import json
import os

import pytest

from dsi_command_center.core.registry import RegistryError, load_registry


def _write_registry(tmp_path, assets_extra=None, corridor_asset_ids=None,
                     corridor_props=None, hazards_extra=None,
                     scenario_json=None, extra_scenarios=None):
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

    default_corridor_props = {
        "id": "barito_barge", "name": "Barito Barge", "commodity": "coal",
        "asset_ids": corridor_asset_ids if corridor_asset_ids is not None else ["kideco_paser"],
        "segments": [{"mode": "barge", "throughput_tpd": 90000.0,
                      "coordinates": [[116.14, -1.64], [116.20, -1.70]]}],
    }
    (reg / "corridors.geojson").write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": corridor_props if corridor_props is not None else default_corridor_props,
            "geometry": None,
        }],
    }))

    hazard_features = [{
        "type": "Feature",
        "properties": {"hazard_type": "flood", "band": "high"},
        "geometry": {"type": "Polygon", "coordinates": [[
            [116.10, -1.70], [116.30, -1.70], [116.30, -1.60], [116.10, -1.60], [116.10, -1.70]]]},
    }]
    if hazards_extra:
        hazard_features.extend(hazards_extra)
    (reg / "hazard_susceptibility.geojson").write_text(json.dumps({
        "type": "FeatureCollection",
        "features": hazard_features,
    }))

    default_scenario = {
        "id": "barito_flood", "name": "Barito Basin Flood", "hazard_type": "flood",
        "band": "high", "window": "2026-02-01/2026-02-28",
        "geometry": {"type": "Polygon", "coordinates": [[
            [116.10, -1.75], [116.35, -1.75], [116.35, -1.55], [116.10, -1.55], [116.10, -1.75]]]},
    }
    (reg / "scenarios" / "barito_flood.json").write_text(json.dumps(
        scenario_json if scenario_json is not None else default_scenario))
    if extra_scenarios:
        for filename, content in extra_scenarios.items():
            (reg / "scenarios" / filename).write_text(json.dumps(content))

    (reg / "economics.yaml").write_text(
        "price_usd_per_tonne:\n"
        "  coal: [85, 130]\n"
        "disruption_days:\n"
        "  flood: {low: [0.5, 1], medium: [1, 3], high: [3, 7]}\n"
        "protection_uplift: [0.15, 0.30]\n"
        "events_per_year: [1, 4]\n"
        "uncertainty_band: 0.33\n"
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


def test_economics_text_carries_the_raw_file_including_comments(tmp_path):
    """economics.yaml is meant to be displayed verbatim in the wall's
    Assumptions panel, so the loaded registry must keep the raw text
    (comments included) alongside the parsed dict -- the dict alone has
    already thrown every comment away."""
    path = _write_registry(tmp_path)
    registry = load_registry(path)
    with open(os.path.join(path, "economics.yaml")) as fh:
        raw = fh.read()
    assert registry.economics_text == raw
    assert "protection_uplift: [0.15, 0.30]" in registry.economics_text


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
            "events_per_year: [1, 4]\n"
            "uncertainty_band: 0.33\n"
            "corridor_weights: {max_segment: 0.7, mean_segment: 0.3}\n"
            "eo_gain: 0.4\n"
            "uc2_weights: {growth: 0.4, pressure: 0.2, excursion: 0.3, stress: 0.1}\n"
            "uc3_weights: {yard_change: 0.3, coastal_flood: 0.4, access: 0.3}\n"
            "change_disruption_days: {clear: [0, 0.5], medium: [0.5, 2], high: [2, 6]}\n"
            "bottleneck_disruption_days: {clear: [0, 1], medium: [1, 4], high: [4, 12]}\n"
        )
    with pytest.raises(RegistryError, match="no price"):
        load_registry(path)


# --- Finding 1: duplicate scenario ids across files must be rejected ---

def test_rejects_duplicate_scenario_id(tmp_path):
    path = _write_registry(tmp_path, extra_scenarios={
        "barito_flood_2.json": {
            "id": "barito_flood", "name": "Duplicate Flood", "hazard_type": "flood",
            "band": "low", "window": "2026-03-01/2026-03-15",
            "geometry": {"type": "Polygon", "coordinates": [[
                [116.10, -1.75], [116.35, -1.75], [116.35, -1.55], [116.10, -1.55], [116.10, -1.75]]]},
        },
    })
    with pytest.raises(RegistryError, match=r"barito_flood.*barito_flood_2\.json"):
        load_registry(path)


# --- Finding 2: required fields read via unguarded dict[...] must raise RegistryError ---

def test_rejects_asset_missing_name(tmp_path):
    bad = {
        "type": "Feature",
        "properties": {
            "id": "no_name", "commodity": "coal",
            "asset_type": "mine", "lon": 100.0, "lat": 0.0,
            "throughput_tpd": 1.0, "source": "test",
        },
        "geometry": {"type": "Polygon", "coordinates": [[
            [99.9, -0.1], [100.1, -0.1], [100.1, 0.1], [99.9, 0.1], [99.9, -0.1]]]},
    }
    with pytest.raises(RegistryError, match="no_name.*name"):
        load_registry(_write_registry(tmp_path, assets_extra=[bad]))


def test_rejects_asset_missing_lon(tmp_path):
    bad = {
        "type": "Feature",
        "properties": {
            "id": "no_lon", "name": "No Lon", "commodity": "coal",
            "asset_type": "mine", "lat": 0.0,
            "throughput_tpd": 1.0, "source": "test",
        },
        "geometry": {"type": "Polygon", "coordinates": [[
            [99.9, -0.1], [100.1, -0.1], [100.1, 0.1], [99.9, 0.1], [99.9, -0.1]]]},
    }
    with pytest.raises(RegistryError, match="no_lon.*lon"):
        load_registry(_write_registry(tmp_path, assets_extra=[bad]))


def test_rejects_asset_non_numeric_lon(tmp_path):
    bad = {
        "type": "Feature",
        "properties": {
            "id": "bad_lon", "name": "Bad Lon", "commodity": "coal",
            "asset_type": "mine", "lon": "abc", "lat": 0.0,
            "throughput_tpd": 1.0, "source": "test",
        },
        "geometry": {"type": "Polygon", "coordinates": [[
            [99.9, -0.1], [100.1, -0.1], [100.1, 0.1], [99.9, 0.1], [99.9, -0.1]]]},
    }
    with pytest.raises(RegistryError, match="bad_lon.*lon"):
        load_registry(_write_registry(tmp_path, assets_extra=[bad]))


def test_rejects_asset_missing_throughput(tmp_path):
    bad = {
        "type": "Feature",
        "properties": {
            "id": "no_tp", "name": "No Throughput", "commodity": "coal",
            "asset_type": "mine", "lon": 100.0, "lat": 0.0,
            "source": "test",
        },
        "geometry": {"type": "Polygon", "coordinates": [[
            [99.9, -0.1], [100.1, -0.1], [100.1, 0.1], [99.9, 0.1], [99.9, -0.1]]]},
    }
    with pytest.raises(RegistryError, match="no_tp.*throughput_tpd"):
        load_registry(_write_registry(tmp_path, assets_extra=[bad]))


def test_rejects_corridor_missing_name(tmp_path):
    props = {
        "id": "barito_barge", "commodity": "coal",
        "asset_ids": ["kideco_paser"],
        "segments": [{"mode": "barge", "throughput_tpd": 90000.0,
                      "coordinates": [[116.14, -1.64], [116.20, -1.70]]}],
    }
    with pytest.raises(RegistryError, match="barito_barge.*name"):
        load_registry(_write_registry(tmp_path, corridor_props=props))


def test_rejects_segment_missing_throughput(tmp_path):
    props = {
        "id": "barito_barge", "name": "Barito Barge", "commodity": "coal",
        "asset_ids": ["kideco_paser"],
        "segments": [{"mode": "barge",
                      "coordinates": [[116.14, -1.64], [116.20, -1.70]]}],
    }
    with pytest.raises(RegistryError, match="barito_barge.*segment 0.*throughput_tpd"):
        load_registry(_write_registry(tmp_path, corridor_props=props))


def test_rejects_segment_non_numeric_throughput(tmp_path):
    props = {
        "id": "barito_barge", "name": "Barito Barge", "commodity": "coal",
        "asset_ids": ["kideco_paser"],
        "segments": [{"mode": "barge", "throughput_tpd": "lots",
                      "coordinates": [[116.14, -1.64], [116.20, -1.70]]}],
    }
    with pytest.raises(RegistryError, match="barito_barge.*segment 0.*throughput_tpd"):
        load_registry(_write_registry(tmp_path, corridor_props=props))


def test_rejects_scenario_missing_name(tmp_path):
    scenario = {
        "id": "barito_flood", "hazard_type": "flood",
        "band": "high", "window": "2026-02-01/2026-02-28",
        "geometry": {"type": "Polygon", "coordinates": [[
            [116.10, -1.75], [116.35, -1.75], [116.35, -1.55], [116.10, -1.55], [116.10, -1.75]]]},
    }
    with pytest.raises(RegistryError, match="barito_flood.*name"):
        load_registry(_write_registry(tmp_path, scenario_json=scenario))


def test_rejects_scenario_missing_geometry(tmp_path):
    scenario = {
        "id": "barito_flood", "name": "Barito Basin Flood", "hazard_type": "flood",
        "band": "high", "window": "2026-02-01/2026-02-28",
    }
    with pytest.raises(RegistryError, match="barito_flood.*geometry"):
        load_registry(_write_registry(tmp_path, scenario_json=scenario))


# --- Finding 3: hazard validation errors must identify which feature failed ---

def test_hazard_error_identifies_feature_index(tmp_path):
    bad_hazard = {
        "type": "Feature",
        "properties": {"hazard_type": "not_a_hazard", "band": "high"},
        "geometry": {"type": "Polygon", "coordinates": [[
            [116.10, -1.70], [116.30, -1.70], [116.30, -1.60], [116.10, -1.60], [116.10, -1.70]]]},
    }
    with pytest.raises(RegistryError, match=r"(feature|hazard).*1.*hazard_type"):
        load_registry(_write_registry(tmp_path, hazards_extra=[bad_hazard]))
