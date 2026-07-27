"""TerraMind's land-cover scheme and the proxy classes this project reads from it.

TerraMind emits ESA WorldCover-style classes. There is no mining, smelter, or
stockpile class, so bare ground, built area, and scrub stand in as a
"disturbed footprint" proxy for extraction, clearing, and yard activity. That
substitution is the single largest interpretive assumption in the pipeline.
"""

LULC_CLASSES = {
    0: "No Data", 1: "Water", 2: "Trees", 3: "Grass", 4: "Flooded Vegetation",
    5: "Crops", 6: "Scrub/Shrub", 7: "Built Area", 8: "Bare Ground", 9: "Snow/Ice",
}

DISTURBANCE_CLASSES = {6, 7, 8}

WATER_CLASS = 1
TREES_CLASS = 2
FLOODED_VEG_CLASS = 4

PIXEL_AREA_HA = 0.01  # one Sentinel-2 10 m pixel = 100 m^2
