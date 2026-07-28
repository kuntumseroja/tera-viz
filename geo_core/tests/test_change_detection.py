import numpy as np
import pytest

from geo_core.change_detection import (
    compute_footprint_growth,
    compute_forest_loss,
    compute_class_area_delta,
)


def test_compute_footprint_growth_detects_new_disturbance():
    lulc_t0 = np.full((10, 10), 2, dtype=np.int64)  # all Trees
    lulc_t1 = lulc_t0.copy()
    lulc_t1[0:5, 0:10] = 8  # half converted to Bare Ground

    result = compute_footprint_growth(lulc_t0, lulc_t1, pixel_area_ha=0.01, disturbance_classes={8})

    assert result["baseline_disturbed_ha"] == 0.0
    assert result["current_disturbed_ha"] == pytest.approx(0.5)
    assert result["growth_ha"] == pytest.approx(0.5)
    assert result["growth_pct"] == 100.0
    assert result["new_disturbance_mask"].sum() == 50


def test_compute_footprint_growth_zero_baseline_zero_growth():
    lulc = np.zeros((5, 5), dtype=np.int64)
    result = compute_footprint_growth(lulc, lulc, pixel_area_ha=0.01, disturbance_classes={8})
    assert result["growth_ha"] == 0.0
    assert result["growth_pct"] == 0.0


def test_compute_footprint_growth_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_footprint_growth(np.zeros((5, 5)), np.zeros((4, 4)), 0.01, {8})


def test_compute_forest_loss_detects_conversion():
    baseline = np.full((10, 10), 2, dtype=np.int64)  # all Trees
    current = baseline.copy()
    current[0:2, 0:10] = 8  # 20 px converted away from Trees

    result = compute_forest_loss(baseline, current, pixel_area_ha=0.01, forest_class=2)

    assert result["baseline_forest_ha"] == pytest.approx(1.0)
    assert result["current_forest_ha"] == pytest.approx(0.8)
    assert result["forest_loss_ha"] == pytest.approx(0.2)
    assert result["forest_loss_pct"] == 20.0
    assert result["deforestation_mask"].sum() == 20


def test_compute_forest_loss_no_baseline_forest_is_compliant():
    lulc = np.full((5, 5), 8, dtype=np.int64)
    result = compute_forest_loss(lulc, lulc, pixel_area_ha=0.01, forest_class=2)
    assert result["baseline_forest_ha"] == 0.0
    assert result["forest_loss_ha"] == 0.0
    assert result["forest_loss_pct"] == 0.0


def test_compute_class_area_delta_accumulation():
    lulc_t0 = np.zeros((10, 10), dtype=np.int64)
    lulc_t0[0:3, :] = 8  # 30 px Bare Ground at T0
    lulc_t1 = np.zeros((10, 10), dtype=np.int64)
    lulc_t1[0:5, :] = 8  # 50 px Bare Ground at T1

    result = compute_class_area_delta(lulc_t0, lulc_t1, class_id=8, pixel_area_ha=0.01)
    assert result["area_t0_ha"] == pytest.approx(0.3)
    assert result["area_t1_ha"] == pytest.approx(0.5)
    assert result["delta_ha"] == pytest.approx(0.2)
    assert result["delta_pct"] == pytest.approx(66.7, abs=0.1)


def test_compute_class_area_delta_with_region_mask():
    lulc_t0 = np.full((10, 10), 8, dtype=np.int64)
    lulc_t1 = np.zeros((10, 10), dtype=np.int64)  # cleared everywhere
    region_mask = np.zeros((10, 10), dtype=bool)
    region_mask[0:5, 0:5] = True  # only look at top-left 25 pixels

    result = compute_class_area_delta(
        lulc_t0, lulc_t1, class_id=8, pixel_area_ha=0.01, region_mask=region_mask
    )
    assert result["area_t0_ha"] == pytest.approx(0.25)
    assert result["area_t1_ha"] == 0.0
    assert result["delta_ha"] == pytest.approx(-0.25)
    assert result["delta_pct"] == -100.0
