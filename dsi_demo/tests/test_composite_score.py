import numpy as np
import pytest

from dsi_demo.composite_score import (
    compute_disturbance_pressure,
    compute_boundary_excursion,
    compute_composite_risk,
)


def test_compute_disturbance_pressure_peaks_at_disturbance_and_decays():
    mask = np.zeros((11, 11), dtype=bool)
    mask[5, 5] = True
    pressure = compute_disturbance_pressure(mask)
    assert pressure[5, 5] == 100.0
    assert pressure[0, 0] < pressure[4, 4] < pressure[5, 5]


def test_compute_disturbance_pressure_empty_mask_is_zero():
    mask = np.zeros((5, 5), dtype=bool)
    pressure = compute_disturbance_pressure(mask)
    assert np.all(pressure == 0)


def test_compute_boundary_excursion_splits_inside_and_outside():
    disturbance = np.zeros((10, 10), dtype=bool)
    disturbance[0:6, 0:1] = True  # 6 disturbed pixels in column 0
    boundary = np.zeros((10, 10), dtype=bool)
    boundary[0:4, :] = True  # boundary covers rows 0-3

    result = compute_boundary_excursion(disturbance, boundary, pixel_area_ha=0.01)

    assert result["inside_ha"] == pytest.approx(0.04)
    assert result["outside_ha"] == pytest.approx(0.02)
    assert result["outside_pct"] == pytest.approx(33.3, abs=0.1)
    assert result["excursion_mask"].sum() == 2


def test_compute_boundary_excursion_shape_mismatch_raises():
    with pytest.raises(ValueError):
        compute_boundary_excursion(np.zeros((5, 5), dtype=bool), np.zeros((4, 4), dtype=bool), 0.01)


def test_compute_composite_risk_weights_and_category():
    components = {
        "a": np.full((3, 3), 80.0, dtype=np.float32),
        "b": np.full((3, 3), 20.0, dtype=np.float32),
    }
    result = compute_composite_risk(components, weights={"a": 0.5, "b": 0.5})
    assert result["mean"] == pytest.approx(50.0)
    assert result["risk_category"] == "HIGH"


def test_compute_composite_risk_renormalizes_over_active_components():
    components = {"a": np.full((2, 2), 90.0, dtype=np.float32)}
    result = compute_composite_risk(components, weights={"a": 0.5, "b": 0.5})
    assert result["mean"] == pytest.approx(90.0)  # only "a" present -> takes full weight


def test_compute_composite_risk_requires_at_least_one_component():
    with pytest.raises(ValueError):
        compute_composite_risk({}, weights={})
