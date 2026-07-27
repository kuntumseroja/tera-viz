import pytest

from dsi_command_center.core.models import Asset
from dsi_command_center.usecases import uc2_landuse_change as uc2

ECONOMICS = {
    "price_usd_per_tonne": {"coal": [85, 130], "cpo": [700, 1100],
                            "ferro_alloy": [1200, 1800]},
    "protection_uplift": [0.15, 0.30],
    "events_per_year": [1, 4],
    "uncertainty_band": 0.33,
    "uc2_weights": {"growth": 0.4, "pressure": 0.2, "excursion": 0.3, "stress": 0.1},
    "change_disruption_days": {"clear": [0, 0.5], "medium": [0.5, 2], "high": [2, 6]},
}

WEIGHTS = ECONOMICS["uc2_weights"]


def _asset(asset_id="rokan_hulu", commodity="cpo", tpd=2400.0):
    return Asset(id=asset_id, name="Rokan Hulu Estate", commodity=commodity,
                 asset_type="plantation", lon=100.78, lat=0.98,
                 throughput_tpd=tpd, source="test",
                 geometry={"type": "Polygon", "coordinates": [[
                     [100.77, 0.97], [100.79, 0.97], [100.79, 0.99],
                     [100.77, 0.99], [100.77, 0.97]]]})


def _metrics(growth_pct=0.0, growth_ha=0.0, pressure_mean=0.0,
             excursion_pct=0.0, stress_pct=0.0):
    return {"growth_pct": growth_pct, "growth_ha": growth_ha,
            "pressure_mean": pressure_mean, "excursion_pct": excursion_pct,
            "stress_pct": stress_pct}


def _metrics_no_excursion(growth_pct=0.0, growth_ha=0.0, pressure_mean=0.0,
                          stress_pct=0.0):
    """Same shape as `_metrics`, but excursion_pct is ABSENT (None) rather
    than measured at zero -- e.g. no licensed boundary polygon was supplied
    for this site (see BOUNDARY_MASK in pipeline/build.py)."""
    return {"growth_pct": growth_pct, "growth_ha": growth_ha,
            "pressure_mean": pressure_mean, "excursion_pct": None,
            "stress_pct": stress_pct}


def test_a_site_with_no_change_scores_zero_priority():
    assert uc2.review_priority(_metrics(), WEIGHTS) == 0.0


def test_a_site_maxed_on_every_component_scores_one_hundred():
    metrics = _metrics(growth_pct=100.0, pressure_mean=100.0,
                       excursion_pct=100.0, stress_pct=100.0)
    assert uc2.review_priority(metrics, WEIGHTS) == 100.0


def test_growth_pct_above_one_hundred_is_clamped_not_unbounded():
    """A site that triples its footprint must not score 300."""
    metrics = _metrics(growth_pct=300.0)
    assert uc2.review_priority(metrics, WEIGHTS) == pytest.approx(40.0)


def test_priority_is_the_weighted_sum_of_its_components():
    metrics = _metrics(growth_pct=50.0, pressure_mean=20.0,
                       excursion_pct=80.0, stress_pct=10.0)
    expected = 0.4 * 50 + 0.2 * 20 + 0.3 * 80 + 0.1 * 10
    assert uc2.review_priority(metrics, WEIGHTS) == pytest.approx(expected)


def test_excursion_drives_priority_harder_than_stress():
    """Change outside the licensed AOI matters more than vegetation stress."""
    excursion_only = uc2.review_priority(_metrics(excursion_pct=100.0), WEIGHTS)
    stress_only = uc2.review_priority(_metrics(stress_pct=100.0), WEIGHTS)
    assert excursion_only > stress_only


def test_score_site_carries_a_text_status_and_the_raw_hectares():
    metrics = _metrics(growth_pct=90.0, growth_ha=412.0, pressure_mean=80.0,
                       excursion_pct=70.0, stress_pct=60.0)
    entry = uc2.score_site(_asset(), metrics, ECONOMICS)

    assert entry["site_id"] == "rokan_hulu"
    assert entry["changed_ha"] == 412.0
    assert entry["status"] == "high"
    assert entry["status_text"] == "High exposure"
    assert entry["var_usd"][1] > entry["var_usd"][0]


def test_a_quiet_site_produces_no_value_at_risk():
    entry = uc2.score_site(_asset(), _metrics(), ECONOMICS)
    assert entry["status"] == "clear"
    assert entry["status_text"] == "Baseline"
    assert entry["var_usd"] == [0.0, 0.0]


def test_sites_are_ranked_worst_first_and_totals_add_up():
    hot = uc2.score_site(_asset("hot"), _metrics(
        growth_pct=95.0, growth_ha=400.0, pressure_mean=90.0,
        excursion_pct=90.0, stress_pct=90.0), ECONOMICS)
    quiet = uc2.score_site(_asset("quiet"), _metrics(growth_ha=12.0), ECONOMICS)

    result = uc2.score([quiet, hot])
    assert [s["site_id"] for s in result["sites"]] == ["hot", "quiet"]
    assert result["total_changed_ha"] == pytest.approx(412.0)
    assert result["sites_for_review"] == 1
    assert result["var_usd"][1] == pytest.approx(hot["var_usd"][1] + quiet["var_usd"][1])


def test_score_of_no_sites_is_an_empty_but_valid_payload():
    result = uc2.score([])
    assert result["sites"] == []
    assert result["total_changed_ha"] == 0.0
    assert result["sites_for_review"] == 0
    assert result["var_usd"] == [0.0, 0.0]


def test_an_absent_component_is_dropped_and_the_rest_reweighted():
    """excursion_pct absent (no boundary polygon) must not behave like a
    hardcoded zero pinned at 0.3 of the composite -- it must be excluded, and
    the other three weights (0.4 + 0.2 + 0.1 = 0.7) renormalised to sum to
    1.0 over what's left."""
    metrics = _metrics_no_excursion(growth_pct=100.0, pressure_mean=100.0,
                                    stress_pct=100.0)
    assert uc2.review_priority(metrics, WEIGHTS) == pytest.approx(100.0)


def test_a_measured_zero_still_counts_unlike_an_absent_component():
    """Distinguish 'absent' from 'measured zero': a genuine 0.0 excursion
    must still pull the composite down by its full 0.3 weight, unlike an
    absent (None) excursion, which is dropped and renormalised away."""
    maxed_elsewhere = dict(growth_pct=100.0, pressure_mean=100.0, stress_pct=100.0)
    absent = uc2.review_priority(_metrics_no_excursion(**maxed_elsewhere), WEIGHTS)
    measured_zero = uc2.review_priority(_metrics(excursion_pct=0.0, **maxed_elsewhere),
                                        WEIGHTS)
    assert absent > measured_zero
    assert measured_zero == pytest.approx(70.0)  # 0.4+0.2+0.1 of 100, 0.3 of 0


def test_a_site_maxed_on_every_available_component_reaches_high_status():
    """With excursion absent (the state of every site in this build today,
    since no licensed boundary polygon exists), a site maxed on growth,
    pressure, and stress must still be able to reach 'high' -- the
    renormalised composite, not a structural 70-point ceiling."""
    metrics = _metrics_no_excursion(growth_pct=100.0, growth_ha=500.0,
                                    pressure_mean=100.0, stress_pct=100.0)
    entry = uc2.score_site(_asset(), metrics, ECONOMICS)
    assert entry["review_priority"] == pytest.approx(100.0)
    assert entry["status"] == "high"
    assert entry["status_text"] == "High exposure"


def test_score_site_reports_excursion_as_zero_and_notes_it_when_absent():
    entry = uc2.score_site(_asset(), _metrics_no_excursion(), ECONOMICS)
    assert entry["excursion_pct"] == 0.0
    assert "excursion_note" in entry
    assert "licensed boundary polygon" in entry["excursion_note"]


def test_ranking_breaks_ties_on_site_id_regardless_of_input_order():
    """Two sites with identical review_priority must rank in a fixed order --
    site id ascending -- regardless of what order the pipeline happens to
    hand them in. Without a tiebreak, sorted() is stable on input order, so
    swapping the input order would silently swap the display order for two
    equally-urgent sites; only a fixture with a genuine tie can catch that,
    since any distinct scores would already produce a well-defined order via
    review_priority alone."""
    same_metrics = _metrics(growth_pct=50.0, pressure_mean=50.0,
                            excursion_pct=50.0, stress_pct=50.0)
    zebra = uc2.score_site(_asset("zebra_site"), same_metrics, ECONOMICS)
    alpha = uc2.score_site(_asset("alpha_site"), same_metrics, ECONOMICS)
    assert zebra["review_priority"] == alpha["review_priority"]

    result_forward = uc2.score([zebra, alpha])
    result_reversed = uc2.score([alpha, zebra])

    assert [s["site_id"] for s in result_forward["sites"]] == ["alpha_site", "zebra_site"]
    assert [s["site_id"] for s in result_reversed["sites"]] == ["alpha_site", "zebra_site"]
