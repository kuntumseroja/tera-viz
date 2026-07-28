"""TerraMind's land-cover scheme and the proxy classes this project reads from it.

TerraMind emits ESA WorldCover-style classes. There is no mining, smelter, or
stockpile class, so bare ground, built area, scrub, and class 9 stand in as a
"disturbed footprint" proxy for extraction, clearing, and yard activity. That
substitution is the single largest interpretive assumption in the pipeline.

Class 9 ("Snow/Ice" in TerraMind's own vocabulary) is a special case of that
substitution. Every asset in this registry sits in equatorial lowland
Indonesia -- roughly 6S to 3N, near sea level -- where snow and ice are
physically impossible. On these rasters class 9 is measured falling on pit
floors, spoil heaps, and other bright, high-albedo bare ground, and
occasionally on cloud. This module therefore relabels it as bright bare
surface rather than snow, and folds it into `DISTURBANCE_CLASSES` so the
brightest, most obviously disturbed ground at a mine no longer falls outside
the disturbance proxy. The honest cost of that fix: this pipeline does not
fetch the Sentinel-2 scene-classification band, so it has no way to tell
spoil apart from cloud within class 9. A heavily clouded scene can therefore
overstate a site's disturbed footprint. That is a known limitation, not a bug
to chase here -- proper cloud masking is future work.
"""
import numpy as np

LULC_CLASSES = {
    0: "No Data", 1: "Water", 2: "Trees", 3: "Grass", 4: "Flooded Vegetation",
    5: "Crops", 6: "Scrub/Shrub", 7: "Built Area", 8: "Bare Ground",
    9: "Bright bare surface (spoil, rock, or cloud)",
}

DISTURBANCE_CLASSES = {6, 7, 8, 9}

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


def class_shares(lulc):
    """Each present class's share of the scene, keyed by class id.

    Feeds the wall's legend percentages (see
    dsi_command_center/pipeline/build_scenes.py._legend_entries): a viewer
    should be able to read, per class, how much of the classified ground it
    covers -- not just that the class is present.

    The denominator is pixels in `classes_present(lulc)` only -- exactly the
    classes the legend itself lists, with the same 0 ("No Data") treatment:
    dropped from both the legend and this denominator whenever a real class
    is also present, so an unclassified pixel never dilutes every real
    class's share. The returned fractions therefore always sum to 1.0 (up to
    floating-point rounding) over the classes actually listed -- a viewer
    summing the legend's percentages sees the whole scene, not a fraction of
    it padded out by pixels the model never classified at all.
    """
    arr = np.asarray(lulc)
    ids = classes_present(arr)
    if not ids:
        return {}
    values, counts = np.unique(arr, return_counts=True)
    counts_by_id = {int(v): int(c) for v, c in zip(values, counts)}
    total = sum(counts_by_id.get(class_id, 0) for class_id in ids)
    if total == 0:
        return {class_id: 0.0 for class_id in ids}
    return {class_id: counts_by_id.get(class_id, 0) / total for class_id in ids}
