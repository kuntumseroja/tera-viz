"""TerraMind's land-cover scheme and the proxy classes this project reads from it.

TerraMind emits ESA WorldCover-style classes. There is no mining, smelter, or
stockpile class, so bare ground, built area, and scrub stand in as a
"disturbed footprint" proxy for extraction, clearing, and yard activity. That
substitution is the single largest interpretive assumption in the pipeline.
"""
import numpy as np

LULC_CLASSES = {
    0: "No Data", 1: "Water", 2: "Trees", 3: "Grass", 4: "Flooded Vegetation",
    5: "Crops", 6: "Scrub/Shrub", 7: "Built Area", 8: "Bare Ground", 9: "Snow/Ice",
}

DISTURBANCE_CLASSES = {6, 7, 8}

WATER_CLASS = 1
TREES_CLASS = 2
FLOODED_VEG_CLASS = 4

PIXEL_AREA_HA = 0.01  # one Sentinel-2 10 m pixel = 100 m^2


def classes_present(lulc):
    """Sorted list of class ids actually present in one classified scene.

    Feeds the wall's legend: a viewer should see a key for the classes this
    scene's classification actually contains, not all ten TerraMind can
    theoretically emit -- an unused class in a legend is noise, not
    information (see dsi_command_center/pipeline/build_scenes.py).

    0 ("No Data") is dropped whenever at least one real class is also
    present -- it is a data-availability marker, not a land-cover type, so
    it would confuse a legend rather than help it. It is kept only in the
    degenerate case where it is the sole class in the scene, so the
    function never silently returns an empty legend for a scene that does
    have classified pixels.
    """
    ids = sorted({int(i) for i in np.unique(np.asarray(lulc))} & set(LULC_CLASSES))
    if len(ids) > 1 and 0 in ids:
        ids.remove(0)
    return ids
