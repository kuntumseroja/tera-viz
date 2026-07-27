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
