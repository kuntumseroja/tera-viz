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
