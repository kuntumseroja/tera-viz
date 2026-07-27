import pytest

from dsi_command_center.core.models import Asset
from dsi_command_center.usecases import uc3_port_bottleneck as uc3

ECONOMICS = {
    "price_usd_per_tonne": {"coal": [85, 130], "cpo": [700, 1100],
                            "ferro_alloy": [1200, 1800]},
    "protection_uplift": [0.15, 0.30],
    "events_per_year": [1, 4],
    "uncertainty_band": 0.33,
    "uc3_weights": {"yard_change": 0.3, "coastal_flood": 0.4, "access": 0.3},
    "bottleneck_disruption_days": {"clear": [0, 1], "medium": [1, 4], "high": [4, 12]},
}

WEIGHTS = ECONOMICS["uc3_weights"]


def _port(asset_id="tarahan_terminal", commodity="coal", tpd=70000.0):
    return Asset(id=asset_id, name="Tarahan Coal Terminal", commodity=commodity,
                 asset_type="port", lon=105.3167, lat=-5.5333,
                 throughput_tpd=tpd, source="test",
                 geometry={"type": "Polygon", "coordinates": [[
                     [105.30, -5.55], [105.33, -5.55], [105.33, -5.52],
                     [105.30, -5.52], [105.30, -5.55]]]})


def _metrics(yard_change_pct=0.0, coastal_flood_pct=0.0, access_exposure=0.0):
    return {"yard_change_pct": yard_change_pct,
            "coastal_flood_pct": coastal_flood_pct,
            "access_exposure": access_exposure}


def _metrics_no_access(yard_change_pct=0.0, coastal_flood_pct=0.0):
    """Same shape as `_metrics`, but access_exposure is ABSENT (None) rather
    than measured at zero -- there is currently no access-corridor exposure
    measurement source anywhere in this pipeline."""
    return {"yard_change_pct": yard_change_pct,
            "coastal_flood_pct": coastal_flood_pct,
            "access_exposure": None}


def test_a_clear_port_scores_zero():
    assert uc3.bottleneck_score(_metrics(), WEIGHTS) == 0.0


def test_coastal_flooding_is_the_heaviest_single_driver():
    flood = uc3.bottleneck_score(_metrics(coastal_flood_pct=100.0), WEIGHTS)
    yard = uc3.bottleneck_score(_metrics(yard_change_pct=100.0), WEIGHTS)
    access = uc3.bottleneck_score(_metrics(access_exposure=100.0), WEIGHTS)
    assert flood > yard
    assert flood > access


def test_bottleneck_score_is_the_weighted_sum():
    metrics = _metrics(yard_change_pct=40.0, coastal_flood_pct=60.0,
                       access_exposure=20.0)
    expected = 0.3 * 40 + 0.4 * 60 + 0.3 * 20
    assert uc3.bottleneck_score(metrics, WEIGHTS) == pytest.approx(expected)


def test_components_are_clamped_to_one_hundred():
    assert uc3.bottleneck_score(_metrics(yard_change_pct=500.0), WEIGHTS) == pytest.approx(30.0)


def test_score_port_reports_days_to_clear_and_a_text_status():
    entry = uc3.score_port(_port(), _metrics(
        yard_change_pct=80.0, coastal_flood_pct=90.0, access_exposure=70.0), ECONOMICS)

    assert entry["status"] == "high"
    assert entry["status_text"] == "High exposure"
    assert entry["days_to_clear"] == pytest.approx(8.0)  # midpoint of [4, 12]
    assert entry["var_usd"][1] > 0


def test_a_clear_port_has_no_value_at_risk():
    entry = uc3.score_port(_port(), _metrics(), ECONOMICS)
    assert entry["status"] == "clear"
    assert entry["status_text"] == "Baseline"
    assert entry["var_usd"] == [0.0, 0.0]


def test_yard_change_is_labelled_as_an_area_proxy_in_the_payload():
    """The wall must never present an area proxy as a vessel or truck count."""
    entry = uc3.score_port(_port(), _metrics(yard_change_pct=30.0), ECONOMICS)
    assert "proxy" in entry["yard_change_note"].lower()
    assert "vessel" in entry["yard_change_note"].lower()


def test_queue_note_does_not_claim_a_measurement_that_was_never_made():
    """access_exposure is a caller-supplied scalar (see port_metrics in
    pipeline/analyze.py) -- nothing resembling a vehicle or laydown-zone
    footprint is computed anywhere. The note must not claim otherwise: that
    would be fabricated provenance on screen, worse than no note at all."""
    entry = uc3.score_port(_port(), _metrics(access_exposure=30.0), ECONOMICS)
    note = entry["queue_note"].lower()
    assert "stationary-vehicle" not in note
    assert "inferred from" not in note
    assert "truck count" in note


def test_ports_are_ranked_worst_first_with_a_clear_count():
    hot = uc3.score_port(_port("hot"), _metrics(
        yard_change_pct=90.0, coastal_flood_pct=90.0, access_exposure=90.0), ECONOMICS)
    quiet = uc3.score_port(_port("quiet"), _metrics(), ECONOMICS)
    mid = uc3.score_port(_port("mid"), _metrics(coastal_flood_pct=100.0,
                                                access_exposure=50.0), ECONOMICS)

    result = uc3.score([quiet, hot, mid])
    assert [p["site_id"] for p in result["ports"]] == ["hot", "mid", "quiet"]
    assert result["ports_total"] == 3
    assert result["ports_clear"] == 1
    assert result["var_usd"][1] == pytest.approx(
        hot["var_usd"][1] + mid["var_usd"][1] + quiet["var_usd"][1])


def test_score_of_no_ports_is_an_empty_but_valid_payload():
    result = uc3.score([])
    assert result["ports"] == []
    assert result["ports_total"] == 0
    assert result["ports_clear"] == 0
    assert result["var_usd"] == [0.0, 0.0]


def test_an_absent_component_is_dropped_and_the_rest_reweighted():
    """access_exposure absent must not behave like a hardcoded zero pinned at
    0.3 of the composite -- it must be excluded, and the other two weights
    (0.3 + 0.4 = 0.7) renormalised to sum to 1.0 over what's left."""
    metrics = _metrics_no_access(yard_change_pct=100.0, coastal_flood_pct=100.0)
    assert uc3.bottleneck_score(metrics, WEIGHTS) == pytest.approx(100.0)


def test_a_measured_zero_still_counts_unlike_an_absent_component():
    """Distinguish 'absent' from 'measured zero': a genuine 0.0 access
    exposure must still pull the composite down by its full 0.3 weight,
    unlike an absent (None) access exposure, which is dropped and
    renormalised away."""
    maxed_elsewhere = dict(yard_change_pct=100.0, coastal_flood_pct=100.0)
    absent = uc3.bottleneck_score(_metrics_no_access(**maxed_elsewhere), WEIGHTS)
    measured_zero = uc3.bottleneck_score(
        _metrics(access_exposure=0.0, **maxed_elsewhere), WEIGHTS)
    assert absent > measured_zero
    assert measured_zero == pytest.approx(70.0)  # 0.3+0.4 of 100, 0.3 of 0


def test_a_port_maxed_on_every_available_component_reaches_high_status():
    """With access_exposure absent (the state of every port in this build
    today, since there is no access-corridor exposure model), a port maxed
    on yard change and coastal flooding must still be able to reach 'high' --
    the renormalised composite, not a structural 70-point ceiling."""
    metrics = _metrics_no_access(yard_change_pct=100.0, coastal_flood_pct=100.0)
    entry = uc3.score_port(_port(), metrics, ECONOMICS)
    assert entry["bottleneck_score"] == pytest.approx(100.0)
    assert entry["status"] == "high"
    assert entry["status_text"] == "High exposure"


def test_score_port_reports_access_exposure_as_zero_and_notes_it_when_absent():
    entry = uc3.score_port(_port(), _metrics_no_access(), ECONOMICS)
    assert entry["access_exposure"] == 0.0
    assert "not a truck count" in entry["queue_note"].lower()


def test_ranking_breaks_ties_on_site_id_regardless_of_input_order():
    """Two ports with identical bottleneck_score must rank in a fixed order --
    site id ascending -- regardless of what order the pipeline happens to hand
    them in. Without a tiebreak, sorted() is stable on input order, so
    swapping the input order would silently swap the display order for two
    equally-urgent ports; only a fixture with a genuine tie can catch that,
    since any distinct scores would already produce a well-defined order via
    bottleneck_score alone."""
    same_metrics = _metrics(yard_change_pct=50.0, coastal_flood_pct=50.0,
                            access_exposure=50.0)
    zebra = uc3.score_port(_port("zebra_port"), same_metrics, ECONOMICS)
    alpha = uc3.score_port(_port("alpha_port"), same_metrics, ECONOMICS)
    assert zebra["bottleneck_score"] == alpha["bottleneck_score"]

    result_forward = uc3.score([zebra, alpha])
    result_reversed = uc3.score([alpha, zebra])

    assert [p["site_id"] for p in result_forward["ports"]] == ["alpha_port", "zebra_port"]
    assert [p["site_id"] for p in result_reversed["ports"]] == ["alpha_port", "zebra_port"]
