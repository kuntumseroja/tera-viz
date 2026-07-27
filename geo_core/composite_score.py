"""
Composite risk-score fusion, generalized from terragrid/iri.py's weighted
multi-component pattern (see `git show feature/terragrid-challenge:terragrid/iri.py`).
Domain-free: callers supply the component maps and their weights.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_disturbance_pressure(disturbance_mask):
    """
    Encroachment-style score (0-100): how close each pixel is to a patch of
    disturbed land. Ported from terragrid/iri.py's compute_encroachment_pressure,
    generalized from "built area" to any binary disturbance mask.
    """
    if not disturbance_mask.any():
        return np.zeros_like(disturbance_mask, dtype=np.float32)

    dist = distance_transform_edt(~disturbance_mask)
    max_dist = max(dist.max(), 1.0)
    pressure = 1.0 - np.clip(dist / max_dist, 0, 1)
    pressure[disturbance_mask] = 1.0
    return np.clip(pressure * 100.0, 0, 100).astype(np.float32)


def compute_boundary_excursion(disturbance_mask, boundary_mask, pixel_area_ha):
    """
    Score how much disturbance falls OUTSIDE a licensed concession/estate
    boundary polygon (encroachment into unlicensed or protected land).

    Args:
        disturbance_mask: 2D bool array, True where land is disturbed/cleared
        boundary_mask: 2D bool array, True where pixel is inside the licensed
            concession/estate polygon (same shape as disturbance_mask)
        pixel_area_ha: area of one pixel in hectares

    Returns:
        dict with inside_ha, outside_ha, outside_pct, excursion_mask
    """
    if disturbance_mask.shape != boundary_mask.shape:
        raise ValueError(
            f"Shape mismatch: disturbance={disturbance_mask.shape} boundary={boundary_mask.shape}"
        )

    inside_mask = disturbance_mask & boundary_mask
    excursion_mask = disturbance_mask & ~boundary_mask

    inside_ha = float(np.sum(inside_mask) * pixel_area_ha)
    outside_ha = float(np.sum(excursion_mask) * pixel_area_ha)
    total_ha = inside_ha + outside_ha
    outside_pct = round(outside_ha / total_ha * 100, 1) if total_ha > 0 else 0.0

    return {
        "inside_ha": round(inside_ha, 2),
        "outside_ha": round(outside_ha, 2),
        "outside_pct": outside_pct,
        "excursion_mask": excursion_mask,
    }


def compute_composite_risk(components, weights):
    """
    Fuse named 0-100 component score maps into a single weighted composite
    map, re-normalizing weights over whichever components are present (same
    active-weight renormalization pattern as terragrid/iri.py's compute_iri —
    lets a caller drop a component, e.g. when SAR is unavailable, without
    manually rebalancing weights).

    Args:
        components: dict of name -> 2D score array (0-100), all same shape
        weights: dict of name -> relative weight (need not sum to 1)

    Returns:
        dict with composite_map (2D, 0-100), mean, risk_category
    """
    if not components:
        raise ValueError("compute_composite_risk requires at least one component")

    shape = next(iter(components.values())).shape
    composite = np.zeros(shape, dtype=np.float32)
    active_weight_sum = sum(weights.get(name, 0) for name in components)

    if active_weight_sum > 0:
        for name, comp_map in components.items():
            composite += (weights.get(name, 0) / active_weight_sum) * comp_map

    composite = np.clip(composite, 0, 100)
    mean_score = float(np.mean(composite))

    if mean_score >= 65:
        risk_category = "CRITICAL"
    elif mean_score >= 45:
        risk_category = "HIGH"
    elif mean_score >= 25:
        risk_category = "MODERATE"
    else:
        risk_category = "LOW"

    return {
        "composite_map": composite,
        "mean": round(mean_score, 1),
        "risk_category": risk_category,
    }
