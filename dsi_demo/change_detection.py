"""
Generic bitemporal LULC change-detection utilities. No DSI-specific class
semantics are hardcoded here — callers (dsi_analysis.py) supply which LULC
class IDs represent "disturbance" or "forest" for their use case.
"""
import numpy as np


def compute_footprint_growth(lulc_t0, lulc_t1, pixel_area_ha, disturbance_classes):
    """
    Compare two co-registered LULC classifications and compute how much new
    "disturbed" footprint (e.g. mining/clearing) appeared between T0 and T1.

    Args:
        lulc_t0: 2D array of LULC class IDs at the baseline date
        lulc_t1: 2D array of LULC class IDs at the current date (same shape)
        pixel_area_ha: area of one pixel in hectares
        disturbance_classes: set/iterable of LULC class IDs counted as "disturbed"

    Returns:
        dict with baseline_disturbed_ha, current_disturbed_ha, growth_ha,
        growth_pct, and new_disturbance_mask (2D bool array of newly-disturbed pixels)
    """
    if lulc_t0.shape != lulc_t1.shape:
        raise ValueError(f"LULC shape mismatch: t0={lulc_t0.shape} t1={lulc_t1.shape}")

    classes = list(disturbance_classes)
    t0_disturbed = np.isin(lulc_t0, classes)
    t1_disturbed = np.isin(lulc_t1, classes)

    baseline_ha = float(np.sum(t0_disturbed) * pixel_area_ha)
    current_ha = float(np.sum(t1_disturbed) * pixel_area_ha)
    new_disturbance_mask = t1_disturbed & ~t0_disturbed
    growth_ha = float(np.sum(new_disturbance_mask) * pixel_area_ha)

    if baseline_ha > 0:
        growth_pct = round(growth_ha / baseline_ha * 100, 1)
    else:
        growth_pct = 100.0 if growth_ha > 0 else 0.0

    return {
        "baseline_disturbed_ha": round(baseline_ha, 2),
        "current_disturbed_ha": round(current_ha, 2),
        "growth_ha": round(growth_ha, 2),
        "growth_pct": growth_pct,
        "new_disturbance_mask": new_disturbance_mask,
    }


def compute_forest_loss(lulc_baseline, lulc_current, pixel_area_ha, forest_class):
    """
    Compute forest-to-non-forest conversion between a fixed baseline (e.g. an
    EUDR cutoff date) and the current classification.

    Returns:
        dict with baseline_forest_ha, current_forest_ha, forest_loss_ha,
        forest_loss_pct, deforestation_mask (2D bool array)
    """
    if lulc_baseline.shape != lulc_current.shape:
        raise ValueError(
            f"LULC shape mismatch: baseline={lulc_baseline.shape} current={lulc_current.shape}"
        )

    was_forest = lulc_baseline == forest_class
    is_forest_now = lulc_current == forest_class

    baseline_forest_ha = float(np.sum(was_forest) * pixel_area_ha)
    current_forest_ha = float(np.sum(is_forest_now) * pixel_area_ha)
    deforestation_mask = was_forest & ~is_forest_now
    loss_ha = float(np.sum(deforestation_mask) * pixel_area_ha)
    loss_pct = round(loss_ha / baseline_forest_ha * 100, 1) if baseline_forest_ha > 0 else 0.0

    return {
        "baseline_forest_ha": round(baseline_forest_ha, 2),
        "current_forest_ha": round(current_forest_ha, 2),
        "forest_loss_ha": round(loss_ha, 2),
        "forest_loss_pct": loss_pct,
        "deforestation_mask": deforestation_mask,
    }


def compute_class_area_delta(lulc_t0, lulc_t1, class_id, pixel_area_ha, region_mask=None):
    """
    Compute the change in area of a single LULC class between two dates,
    optionally restricted to a region mask (e.g. a port/stockyard boundary).
    Positive delta = accumulation, negative = depletion.
    """
    if lulc_t0.shape != lulc_t1.shape:
        raise ValueError(f"LULC shape mismatch: t0={lulc_t0.shape} t1={lulc_t1.shape}")

    t0_mask = lulc_t0 == class_id
    t1_mask = lulc_t1 == class_id
    if region_mask is not None:
        t0_mask = t0_mask & region_mask
        t1_mask = t1_mask & region_mask

    area_t0 = float(np.sum(t0_mask) * pixel_area_ha)
    area_t1 = float(np.sum(t1_mask) * pixel_area_ha)
    delta_ha = round(area_t1 - area_t0, 2)
    delta_pct = round(delta_ha / area_t0 * 100, 1) if area_t0 > 0 else (100.0 if delta_ha > 0 else 0.0)

    return {
        "area_t0_ha": round(area_t0, 2),
        "area_t1_ha": round(area_t1, 2),
        "delta_ha": delta_ha,
        "delta_pct": delta_pct,
    }
