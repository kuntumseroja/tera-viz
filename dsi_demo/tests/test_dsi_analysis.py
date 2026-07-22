import numpy as np
import pytest

from dsi_demo.dsi_analysis import _score_export_plausibility


def test_score_export_plausibility_flags_large_discrepancy():
    lulc_t0 = np.full((10, 10), 2, dtype=np.int64)
    lulc_t1 = lulc_t0.copy()
    lulc_t1[0:5, :] = 8  # 50 px * 0.01 ha = 0.5 ha newly disturbed

    result = _score_export_plausibility(
        lulc_t0, lulc_t1, declared_volume_tonnes=10000.0, yield_factor_tonnes_per_ha=1000.0,
    )
    assert result["estimated_volume_tonnes"] == pytest.approx(500.0)
    assert result["discrepancy_pct"] == pytest.approx(1900.0)
    assert result["flagged"] is True


def test_score_export_plausibility_within_threshold_not_flagged():
    lulc_t0 = np.full((10, 10), 2, dtype=np.int64)
    lulc_t1 = lulc_t0.copy()
    lulc_t1[0:5, :] = 8  # 0.5 ha growth

    result = _score_export_plausibility(
        lulc_t0, lulc_t1, declared_volume_tonnes=520.0, yield_factor_tonnes_per_ha=1000.0,
    )
    assert result["flagged"] is False


from dsi_demo.dsi_analysis import _score_deforestation_risk


def test_score_deforestation_risk_flags_conversion_inside_boundary():
    baseline = np.full((10, 10), 2, dtype=np.int64)
    current = baseline.copy()
    current[0:3, :] = 8
    boundary = np.ones((10, 10), dtype=bool)

    result = _score_deforestation_risk(baseline, current, boundary)
    assert result["forest_loss_ha"] == pytest.approx(0.3)
    assert result["eudr_status"] == "NON_COMPLIANT"


def test_score_deforestation_risk_ignores_loss_outside_boundary():
    baseline = np.full((10, 10), 2, dtype=np.int64)
    current = baseline.copy()
    current[0:3, :] = 8
    boundary = np.zeros((10, 10), dtype=bool)
    boundary[5:10, :] = True  # boundary doesn't cover the cleared rows

    result = _score_deforestation_risk(baseline, current, boundary)
    assert result["forest_loss_ha"] == 0.0
    assert result["eudr_status"] == "COMPLIANT"


from dsi_demo.dsi_analysis import _score_stockpile_activity


def test_score_stockpile_activity_detects_accumulation():
    lulc_t0 = np.zeros((10, 10), dtype=np.int64)
    lulc_t0[0:2, :] = 8
    lulc_t1 = np.zeros((10, 10), dtype=np.int64)
    lulc_t1[0:4, :] = 8
    port_boundary = np.ones((10, 10), dtype=bool)

    result = _score_stockpile_activity(lulc_t0, lulc_t1, port_boundary)
    assert result["delta_ha"] == pytest.approx(0.2)
    assert result["activity"] == "ACCUMULATION"


def test_score_stockpile_activity_detects_depletion():
    lulc_t0 = np.full((10, 10), 8, dtype=np.int64)
    lulc_t1 = np.zeros((10, 10), dtype=np.int64)
    port_boundary = np.ones((10, 10), dtype=bool)

    result = _score_stockpile_activity(lulc_t0, lulc_t1, port_boundary)
    assert result["delta_ha"] < 0
    assert result["activity"] == "DEPLETION (likely shipment)"


from dsi_demo.dsi_analysis import _score_concession_compliance


def test_score_concession_compliance_detects_excursion():
    lulc = np.zeros((10, 10), dtype=np.int64)
    lulc[0:6, 0:1] = 8  # disturbed (Bare Ground) column, rows 0-5
    boundary = np.zeros((10, 10), dtype=bool)
    boundary[0:4, :] = True  # boundary only covers rows 0-3

    result = _score_concession_compliance(lulc, boundary)
    assert result["outside_ha"] == pytest.approx(0.02)  # rows 4-5, col 0 -> 2 px
    assert result["risk_category"] in {"LOW", "MODERATE", "HIGH", "CRITICAL"}


def test_score_concession_compliance_no_disturbance_is_low_risk():
    lulc = np.full((10, 10), 2, dtype=np.int64)  # all Trees, nothing disturbed
    boundary = np.ones((10, 10), dtype=bool)

    result = _score_concession_compliance(lulc, boundary)
    assert result["outside_ha"] == 0.0
    assert result["risk_category"] == "LOW"
