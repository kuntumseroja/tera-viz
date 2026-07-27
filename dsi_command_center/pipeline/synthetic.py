"""Deterministic synthetic rasters, so the whole pipeline can run with no
network, no GPU, and no model download.

This is how the committed demo artifact is produced reproducibly and how CI
exercises the pipeline end to end. The seed is derived from the asset id, so
each site looks different and every site looks the same on every run.
"""
import hashlib

import numpy as np

from dsi_command_center.core.lulc import (
    DISTURBANCE_CLASSES, FLOODED_VEG_CLASS, TREES_CLASS, WATER_CLASS,
)

TILE_SIZE = 224
BAND_COUNT = 12


def _seed_for(asset_id):
    return int(hashlib.sha256(asset_id.encode("utf-8")).hexdigest()[:8], 16)


def synthetic_site_arrays(asset_id):
    """Build a plausible, deterministic before/after pair for one site."""
    rng = np.random.RandomState(_seed_for(asset_id))

    lulc_t0 = np.full((TILE_SIZE, TILE_SIZE), TREES_CLASS, dtype=np.int64)
    lulc_t0[:40, :] = WATER_CLASS
    lulc_t0[rng.rand(TILE_SIZE, TILE_SIZE) < 0.12] = 5  # scattered crops

    lulc_t1 = lulc_t0.copy()

    # A rectangular clearing whose size and position vary by site.
    height = 20 + rng.randint(0, 70)
    width = 20 + rng.randint(0, 70)
    top = 40 + rng.randint(0, TILE_SIZE - height - 40)
    left = rng.randint(0, TILE_SIZE - width)
    lulc_t1[top:top + height, left:left + width] = sorted(DISTURBANCE_CLASSES)[-1]

    # Occasional flooding, deterministic per site.
    if rng.rand() < 0.4:
        flood_height = 10 + rng.randint(0, 30)
        lulc_t1[40:40 + flood_height, :] = FLOODED_VEG_CLASS

    s2_t0 = rng.rand(BAND_COUNT, TILE_SIZE, TILE_SIZE).astype(np.float32) * 3000
    s2_t1 = rng.rand(BAND_COUNT, TILE_SIZE, TILE_SIZE).astype(np.float32) * 3000
    sar = rng.rand(2, TILE_SIZE, TILE_SIZE).astype(np.float32)

    return {"s2_t0": s2_t0, "s2_t1": s2_t1, "lulc_t0": lulc_t0,
            "lulc_t1": lulc_t1, "sar": sar}
