import numpy as np
import pytest

from dsi_command_center.core.lulc import (
    DISTURBANCE_CLASSES, FLOODED_VEG_CLASS, PIXEL_AREA_HA, TREES_CLASS, WATER_CLASS,
)
from dsi_command_center.pipeline.analyze import (
    eo_signal_for_site, extract_lulc_classes, mask_unobserved_classes,
    observed_mask_from_stacks, port_metrics, site_change_metrics,
)

SIZE = 10


def _uniform(class_id):
    return np.full((SIZE, SIZE), class_id, dtype=np.int64)


def _with_patch(base_class, patch_class, rows, cols):
    grid = _uniform(base_class)
    grid[:rows, :cols] = patch_class
    return grid


def test_extract_lulc_classes_reduces_a_logit_tensor_to_class_ids():
    logits = np.zeros((1, 10, SIZE, SIZE), dtype=np.float32)
    logits[0, 7] = 5.0  # built area wins everywhere
    assert extract_lulc_classes(logits).shape == (SIZE, SIZE)
    assert np.all(extract_lulc_classes(logits) == 7)


def test_extract_lulc_classes_passes_through_a_2d_class_map():
    grid = _uniform(3)
    np.testing.assert_array_equal(extract_lulc_classes(grid), grid)


def test_extract_lulc_classes_reduces_unbatched_3d_logits():
    """(classes, h, w) with no leading batch dim must also argmax over class axis."""
    logits = np.zeros((10, SIZE, SIZE), dtype=np.float32)
    logits[8] = 5.0  # bare ground wins everywhere
    result = extract_lulc_classes(logits)
    assert result.shape == (SIZE, SIZE)
    assert np.all(result == 8)


def test_extract_lulc_classes_unwraps_a_dict_of_named_outputs():
    """TerraMind's generate() returns {"LULC": tensor, ...}; only the tensor matters."""
    import torch
    logits = torch.zeros((1, 10, SIZE, SIZE), dtype=torch.float32)
    logits[0, 2] = 5.0  # trees win everywhere
    result = extract_lulc_classes({"LULC": logits})
    assert isinstance(result, np.ndarray)
    assert result.shape == (SIZE, SIZE)
    assert np.all(result == 2)


def test_extract_lulc_classes_handles_a_torch_tensor_directly():
    import torch
    logits = torch.zeros((1, 10, SIZE, SIZE), dtype=torch.float32)
    logits[0, 4] = 5.0  # flooded vegetation wins everywhere
    result = extract_lulc_classes(logits)
    assert isinstance(result, np.ndarray)
    assert result.shape == (SIZE, SIZE)
    assert np.all(result == 4)


def test_no_change_between_dates_yields_zero_growth():
    grid = _uniform(TREES_CLASS)
    metrics = site_change_metrics(grid, grid.copy())
    assert metrics["growth_ha"] == 0.0
    assert metrics["growth_pct"] == 0.0


def test_forest_cleared_to_bare_ground_registers_as_growth():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=5, cols=SIZE)  # half the tile goes bare
    metrics = site_change_metrics(t0, t1)

    assert metrics["growth_ha"] == pytest.approx(50 * PIXEL_AREA_HA)
    assert metrics["pressure_mean"] > 0


def test_change_inside_the_boundary_produces_no_excursion():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=5, cols=SIZE)
    boundary = np.zeros((SIZE, SIZE), dtype=bool)
    boundary[:5, :] = True  # boundary covers exactly the disturbed half

    assert site_change_metrics(t0, t1, boundary)["excursion_pct"] == 0.0


def test_change_outside_the_boundary_is_reported_as_excursion():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=5, cols=SIZE)
    boundary = np.zeros((SIZE, SIZE), dtype=bool)
    boundary[5:, :] = True  # boundary covers the untouched half

    assert site_change_metrics(t0, t1, boundary)["excursion_pct"] == 100.0


def test_no_boundary_supplied_means_no_excursion_claim():
    """Absent a licensed boundary, the scorer must not invent a violation --
    and must not silently report a measured zero either. `None` signals
    ABSENT, distinct from an actual zero excursion, so
    uc2.review_priority can drop the component instead of scoring it as if
    it had been checked and found clean."""
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=5, cols=SIZE)
    assert site_change_metrics(t0, t1, None)["excursion_pct"] is None


def test_flooded_vegetation_appearing_raises_the_stress_signal():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, FLOODED_VEG_CLASS, rows=3, cols=SIZE)
    metrics = site_change_metrics(t0, t1)
    assert metrics["stress_pct"] == pytest.approx(30.0)


def test_flooded_vegetation_receding_cannot_produce_negative_stress():
    """A shrinking flood signal must clamp at zero, not go negative."""
    t0 = _with_patch(TREES_CLASS, FLOODED_VEG_CLASS, rows=5, cols=SIZE)  # 50% flooded at t0
    t1 = _with_patch(TREES_CLASS, FLOODED_VEG_CLASS, rows=2, cols=SIZE)  # recedes to 20% at t1
    metrics = site_change_metrics(t0, t1)
    assert metrics["stress_pct"] == 0.0


def test_eo_signal_rises_with_observed_water_and_disturbance():
    dry = eo_signal_for_site(_uniform(TREES_CLASS))
    wet = eo_signal_for_site(_with_patch(TREES_CLASS, WATER_CLASS, rows=5, cols=SIZE))
    assert dry == 0.0
    assert wet == pytest.approx(50.0)


def test_eo_signal_is_bounded_at_one_hundred():
    assert eo_signal_for_site(_uniform(WATER_CLASS)) == 100.0


def test_port_metrics_report_yard_change_and_coastal_flooding():
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=2, cols=SIZE)
    metrics = port_metrics(t0, t1, coastal_susceptibility=55.0, access_exposure=30.0)

    assert metrics["yard_change_pct"] > 0
    assert metrics["access_exposure"] == 30.0
    assert 0 <= metrics["coastal_flood_pct"] <= 100


def test_flooded_port_scores_higher_than_a_dry_one():
    dry_t1 = _uniform(TREES_CLASS)
    wet_t1 = _with_patch(TREES_CLASS, WATER_CLASS, rows=6, cols=SIZE)
    t0 = _uniform(TREES_CLASS)

    dry = port_metrics(t0, dry_t1, coastal_susceptibility=55.0, access_exposure=0.0)
    wet = port_metrics(t0, wet_t1, coastal_susceptibility=55.0, access_exposure=0.0)
    assert wet["coastal_flood_pct"] > dry["coastal_flood_pct"]


def test_port_metrics_reports_access_exposure_as_absent_when_none_is_supplied():
    """No access-corridor exposure measurement exists anywhere in this
    pipeline yet. `port_metrics` must pass that absence through as `None`,
    not silently fabricate a zero, so uc3.bottleneck_score can drop the
    component from the composite instead of scoring an unmeasured corridor
    as a clear one."""
    t0 = _uniform(TREES_CLASS)
    t1 = _with_patch(TREES_CLASS, 8, rows=2, cols=SIZE)
    metrics = port_metrics(t0, t1, coastal_susceptibility=55.0, access_exposure=None)
    assert metrics["access_exposure"] is None


def test_observed_mask_from_stacks_is_true_only_where_every_stack_has_data():
    t0 = np.ones((2, SIZE, SIZE), dtype=np.float32)
    t1 = np.ones((2, SIZE, SIZE), dtype=np.float32)
    t0[:, :4, :] = 0.0  # top four rows unobserved at t0
    t1[:, :2, :] = 0.0  # top two rows unobserved at t1

    observed = observed_mask_from_stacks(t0, t1)
    assert observed.shape == (SIZE, SIZE)
    assert not observed[:4, :].any()  # t0's miss covers t1's miss
    assert observed[4:, :].all()


def test_observed_mask_from_stacks_with_one_stack_is_just_that_stacks_coverage():
    t1 = np.ones((3, SIZE, SIZE), dtype=np.float32)
    t1[:, 0, :] = 0.0
    observed = observed_mask_from_stacks(t1)
    assert not observed[0, :].any()
    assert observed[1:, :].all()


def test_mask_unobserved_classes_forces_nodata_class_and_does_not_mutate_input():
    lulc = _uniform(WATER_CLASS)
    original = lulc.copy()
    observed = np.ones((SIZE, SIZE), dtype=bool)
    observed[:3, :] = False

    masked = mask_unobserved_classes(lulc, observed)

    assert np.all(masked[:3, :] == 0)
    assert np.all(masked[3:, :] == WATER_CLASS)
    np.testing.assert_array_equal(lulc, original)  # input untouched


def test_site_change_metrics_excludes_unobserved_area_from_stress_denominator():
    """A granule that misses part of the AOI must not have its unobserved
    region silently dilute a percentage of the scene -- reproduces the bug
    class behind Taboneo Anchorage's inflated coastal_flood_pct, at the
    site_change_metrics/stress_pct level."""
    t0 = _uniform(TREES_CLASS)
    # Flooded vegetation fills the entire left half of the tile (rows 0-9,
    # cols 0-4) -- exactly the half that stays observed below.
    t1 = _with_patch(TREES_CLASS, FLOODED_VEG_CLASS, rows=SIZE, cols=SIZE // 2)

    observed = np.ones((SIZE, SIZE), dtype=bool)
    observed[:, SIZE // 2:] = False  # right half of the tile is nodata
    t0_masked = mask_unobserved_classes(t0, observed)
    t1_masked = mask_unobserved_classes(t1, observed)

    metrics = site_change_metrics(t0_masked, t1_masked, observed_mask=observed)
    # Flooded vegetation covers 50% of the full tile but 100% of the
    # observed (left) half -- the percentage must reflect the latter.
    assert metrics["stress_pct"] == pytest.approx(100.0)


def test_eo_signal_excludes_unobserved_area_from_its_denominator():
    # Water fills the entire left half of the tile -- exactly the half that
    # stays observed below.
    t1 = _with_patch(TREES_CLASS, WATER_CLASS, rows=SIZE, cols=SIZE // 2)
    observed = np.ones((SIZE, SIZE), dtype=bool)
    observed[:, SIZE // 2:] = False  # right half unobserved
    t1_masked = mask_unobserved_classes(t1, observed)

    # Water is 50% of the full tile but 100% of the observed (left) half.
    assert eo_signal_for_site(t1_masked, observed) == 100.0
    assert eo_signal_for_site(t1_masked) == 50.0


def test_port_coastal_flood_reflects_observed_area_not_the_full_raster():
    """Reproduces the Taboneo Anchorage bug directly: a port scene that is
    46% nodata must not have coastal_flood_pct computed as though the
    nodata region were dry (or, worse, water) ground."""
    t0 = _uniform(TREES_CLASS)
    t1 = _uniform(WATER_CLASS)  # entirely water where observed
    observed = np.ones((SIZE, SIZE), dtype=bool)
    observed[:, SIZE // 2:] = False  # right half nodata
    t0_masked = mask_unobserved_classes(t0, observed)
    t1_masked = mask_unobserved_classes(t1, observed)

    metrics = port_metrics(t0_masked, t1_masked, coastal_susceptibility=0.0,
                           access_exposure=None, observed_mask=observed)
    # Every observed pixel is water -> 100%, not 50% diluted by nodata.
    assert metrics["coastal_flood_pct"] == 100.0


def test_disturbance_classes_match_the_documented_proxy_set():
    """Class 9 ("Bright bare surface (spoil, rock, or cloud)") is included:
    on these equatorial lowland sites it is TerraMind's Snow/Ice class
    falling on pit floors and spoil heaps, not snow, and it must count
    toward the disturbed-footprint proxy alongside bare ground, built area,
    and scrub."""
    assert DISTURBANCE_CLASSES == {6, 7, 8, 9}
