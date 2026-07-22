"""
DSI TerraMind Analysis Engine.

Split into pure `_score_*` functions (unit-tested without a GPU or model
weights) and the DSITerraMindAnalyzer class (Task 9) that calls TerraMind and
delegates to these functions.
"""
import numpy as np

from dsi_demo.change_detection import compute_footprint_growth
from dsi_demo.dsi_config import DISTURBANCE_CLASSES, PIXEL_AREA_HA


def _score_export_plausibility(
    lulc_t0, lulc_t1, declared_volume_tonnes, yield_factor_tonnes_per_ha,
    boundary_mask=None, discrepancy_threshold_pct=25.0,
):
    """
    Cross-check a declared export volume against satellite-observed
    disturbed-footprint growth between two dates.

    Args:
        lulc_t0: 2D LULC class array, baseline date
        lulc_t1: 2D LULC class array, current date
        declared_volume_tonnes: exporter-declared production for the period
        yield_factor_tonnes_per_ha: assumed tonnes of production per hectare
            of newly-disturbed footprint (commodity/site-specific estimate)
        boundary_mask: optional 2D bool array restricting analysis to a
            licensed concession boundary
        discrepancy_threshold_pct: |discrepancy| at or above this flags for review

    Returns:
        dict with footprint_growth_ha, estimated_volume_tonnes,
        declared_volume_tonnes, discrepancy_pct, flagged, new_disturbance_mask
    """
    if boundary_mask is not None:
        lulc_t0 = np.where(boundary_mask, lulc_t0, -1)
        lulc_t1 = np.where(boundary_mask, lulc_t1, -1)

    growth = compute_footprint_growth(lulc_t0, lulc_t1, PIXEL_AREA_HA, DISTURBANCE_CLASSES)
    estimated_volume_tonnes = round(growth["growth_ha"] * yield_factor_tonnes_per_ha, 1)

    if estimated_volume_tonnes > 0:
        discrepancy_pct = round(
            (declared_volume_tonnes - estimated_volume_tonnes) / estimated_volume_tonnes * 100, 1
        )
    else:
        discrepancy_pct = 0.0 if declared_volume_tonnes == 0 else 100.0

    flagged = abs(discrepancy_pct) >= discrepancy_threshold_pct

    return {
        "footprint_growth_ha": growth["growth_ha"],
        "estimated_volume_tonnes": estimated_volume_tonnes,
        "declared_volume_tonnes": declared_volume_tonnes,
        "discrepancy_pct": discrepancy_pct,
        "flagged": flagged,
        "new_disturbance_mask": growth["new_disturbance_mask"],
    }
