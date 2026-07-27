import pytest

from dsi_command_center.core.corridor_graph import (
    BAND_SCORE, active_hazards, apply_eo_modulation, asset_exposure,
    coastal_susceptibility_score, corridor_exposure, segment_exposure,
)
from dsi_command_center.core.models import (
    Asset, Corridor, HazardBand, Scenario, Segment,
)

WEIGHTS = {"max_segment": 0.7, "mean_segment": 0.3}


def _box(min_lon, min_lat, max_lon, max_lat):
    return {"type": "Polygon", "coordinates": [[
        [min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat],
        [min_lon, max_lat], [min_lon, min_lat]]]}


def _asset(asset_id="mine_a", lon=100.0, lat=0.0, half=0.01):
    return Asset(
        id=asset_id, name=asset_id, commodity="coal", asset_type="mine",
        lon=lon, lat=lat, throughput_tpd=1000.0, source="test",
        geometry=_box(lon - half, lat - half, lon + half, lat + half))


def _hazard(hazard_type="flood", band="high", bbox=(99.5, -0.5, 100.5, 0.5)):
    return HazardBand(hazard_type=hazard_type, band=band, geometry=_box(*bbox))


def _corridor(segments):
    return Corridor(id="c1", name="C1", commodity="coal",
                    asset_ids=["mine_a"], segments=segments)


def test_asset_outside_every_hazard_scores_zero():
    result = asset_exposure(_asset(lon=130.0, lat=-8.0), [_hazard()])
    assert result["score"] == 0.0
    assert result["hazard_types"] == []


def test_asset_inside_a_high_band_scores_the_high_band_value():
    result = asset_exposure(_asset(), [_hazard(band="high")])
    assert result["score"] == BAND_SCORE["high"]
    assert result["band"] == "high"
    assert result["hazard_types"] == ["flood"]


def test_overlapping_bands_take_the_worst_not_the_sum():
    """Two hazards must never push a score above the worst single band."""
    hazards = [_hazard(band="low"), _hazard(hazard_type="landslide", band="high")]
    result = asset_exposure(_asset(), hazards)
    assert result["score"] == BAND_SCORE["high"]
    assert sorted(result["hazard_types"]) == ["flood", "landslide"]


def test_segment_crossing_a_hazard_is_exposed_even_when_endpoints_are_outside():
    """A barge route that merely transits a flood zone is still disrupted."""
    segment = Segment(mode="barge", throughput_tpd=1000.0,
                      coordinates=[[98.0, 0.0], [102.0, 0.0]])
    result = segment_exposure(segment, [_hazard(band="high")])
    assert result["score"] == BAND_SCORE["high"]


def test_segment_clear_of_all_hazards_scores_zero():
    segment = Segment(mode="rail", throughput_tpd=1000.0,
                      coordinates=[[130.0, -8.0], [131.0, -8.0]])
    assert segment_exposure(segment, [_hazard()])["score"] == 0.0


def test_eo_modulation_raises_the_score_and_clamps_at_100():
    assert apply_eo_modulation(50.0, 0.0, 0.4) == 50.0
    assert apply_eo_modulation(50.0, 100.0, 0.4) == 90.0
    assert apply_eo_modulation(90.0, 100.0, 0.4) == 100.0


def test_eo_modulation_never_lowers_a_static_score():
    """Absence of an observed signal is not evidence of safety."""
    assert apply_eo_modulation(70.0, 0.0, 0.4) == 70.0


def test_corridor_score_is_dominated_by_its_worst_segment():
    exposed = Segment(mode="barge", throughput_tpd=1000.0,
                      coordinates=[[99.9, 0.0], [100.1, 0.0]])
    clear = Segment(mode="rail", throughput_tpd=1000.0,
                    coordinates=[[130.0, -8.0], [131.0, -8.0]])
    result = corridor_exposure(_corridor([exposed, clear]), [_hazard(band="high")],
                               eo_signals={}, weights=WEIGHTS, eo_gain=0.4)

    expected = 0.7 * 85.0 + 0.3 * (85.0 / 2)
    assert result["score"] == pytest.approx(expected)
    assert result["max_segment"] == 85.0
    assert result["worst_segment_index"] == 0
    assert result["status"] == "high"


def test_corridor_with_no_hazards_is_clear():
    clear = Segment(mode="rail", throughput_tpd=1000.0,
                    coordinates=[[130.0, -8.0], [131.0, -8.0]])
    result = corridor_exposure(_corridor([clear]), [], eo_signals={},
                               weights=WEIGHTS, eo_gain=0.4)
    assert result["score"] == 0.0
    assert result["status"] == "clear"


def test_eo_signal_escalates_a_medium_corridor_into_high():
    segment = Segment(mode="barge", throughput_tpd=1000.0,
                      coordinates=[[99.9, 0.0], [100.1, 0.0]])
    corridor = _corridor([segment])
    hazards = [_hazard(band="medium")]

    without = corridor_exposure(corridor, hazards, {}, WEIGHTS, 0.4)
    with_signal = corridor_exposure(corridor, hazards, {"c1": 100.0}, WEIGHTS, 0.4)

    assert without["status"] == "medium"
    assert with_signal["score"] > without["score"]
    assert with_signal["status"] == "high"


def test_active_hazards_returns_baseline_when_no_scenario_is_active():
    baseline = [_hazard()]
    scenarios = {"s1": Scenario(id="s1", name="S1", hazard_type="flood", band="high",
                                window="", geometry=_box(0, 0, 1, 1))}
    assert active_hazards(baseline, scenarios, []) == baseline


def test_active_scenario_is_appended_as_an_extra_hazard_band():
    baseline = [_hazard(band="low")]
    scenarios = {"s1": Scenario(id="s1", name="S1", hazard_type="flood", band="high",
                                window="", geometry=_box(99.0, -1.0, 101.0, 1.0))}
    result = active_hazards(baseline, scenarios, ["s1"])

    assert len(result) == 2
    assert asset_exposure(_asset(), result)["score"] == BAND_SCORE["high"]


def test_unknown_scenario_id_is_ignored_rather_than_crashing_the_wall():
    baseline = [_hazard()]
    assert active_hazards(baseline, {}, ["does_not_exist"]) == baseline


def test_coastal_susceptibility_reads_the_flood_band_the_port_sits_in():
    port = _asset("port_a")
    assert coastal_susceptibility_score(port, [_hazard(band="medium")]) == BAND_SCORE["medium"]


def test_coastal_susceptibility_ignores_non_flood_hazards():
    """A port's AOI can intersect a wildfire or seismic band (riau_haze,
    sulawesi_seismic in the real registry) without that implying anything
    about coastal/flood exposure."""
    port = _asset("port_a")
    hazards = [_hazard(hazard_type="seismic", band="high"),
               _hazard(hazard_type="wildfire", band="high")]
    assert coastal_susceptibility_score(port, hazards) == 0.0


def test_coastal_susceptibility_reacts_to_an_activated_flood_scenario():
    """Activating a flood scenario over a port must be able to raise its
    coastal susceptibility above the static baseline band -- the same way an
    activated scenario raises a corridor's exposure."""
    port = _asset("port_a")
    baseline = [_hazard(band="medium")]
    scenarios = {"s1": Scenario(id="s1", name="S1", hazard_type="flood", band="high",
                                window="", geometry=_box(99.5, -0.5, 100.5, 0.5))}
    escalated = active_hazards(baseline, scenarios, ["s1"])

    assert coastal_susceptibility_score(port, baseline) == BAND_SCORE["medium"]
    assert coastal_susceptibility_score(port, escalated) == BAND_SCORE["high"]


def test_coastal_susceptibility_is_zero_outside_every_flood_band():
    port = _asset("port_a", lon=130.0, lat=-8.0)
    assert coastal_susceptibility_score(port, [_hazard(band="high")]) == 0.0


def test_corridor_score_float_noise_is_rounded_to_two_decimals():
    """An unrounded score reaches the display verbatim, sitting beside neatly rounded fields.

    Verify that a realistic 3-segment corridor with exposures [85.0, 55.0, 0.0]
    produces score = 73.5 exactly, not 73.49999999999999 or similar float artifacts.
    """
    high_segment = Segment(mode="barge", throughput_tpd=1000.0,
                          coordinates=[[99.9, 0.0], [100.1, 0.0]])
    medium_segment = Segment(mode="barge", throughput_tpd=1000.0,
                            coordinates=[[100.9, 0.0], [101.1, 0.0]])
    clear_segment = Segment(mode="rail", throughput_tpd=1000.0,
                           coordinates=[[130.0, -8.0], [131.0, -8.0]])

    hazards = [
        _hazard(band="high", bbox=(99.5, -0.5, 100.5, 0.5)),
        _hazard(band="medium", bbox=(100.5, -0.5, 101.5, 0.5)),
    ]

    result = corridor_exposure(_corridor([high_segment, medium_segment, clear_segment]),
                              hazards, eo_signals={}, weights=WEIGHTS, eo_gain=0.4)

    # max_segment = 85.0, mean_segment = (85 + 55 + 0) / 3 = 46.67
    # score = 0.7 * 85.0 + 0.3 * 46.67 = 73.5
    assert result["score"] == 73.5
