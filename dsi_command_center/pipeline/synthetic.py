"""Deterministic synthetic rasters, so the whole pipeline can run with no
network, no GPU, and no model download.

This is how the committed demo artifact is produced reproducibly and how CI
exercises the pipeline end to end. The seed is derived from the asset id, so
each site looks different and every site looks the same on every run.

The Sentinel-2 and Sentinel-1 stacks are deliberately *not* independent
noise: they are synthesised from the land-cover map so that an optical tile
visually resembles the land cover it stands for, and so the before/after
pair genuinely shows the clearing that ``lulc_t1`` introduces.
"""
import hashlib

import numpy as np

from dsi_command_center.core.lulc import (
    DISTURBANCE_CLASSES, FLOODED_VEG_CLASS, TREES_CLASS, WATER_CLASS,
)

TILE_SIZE = 224
BAND_COUNT = 12

# Per-class band signatures, in the same 0-3000 "DN" scale the old uniform
# noise used. Column order matches a typical Sentinel-2 L2A stack: coastal
# aerosol, blue, green, red, red-edge 1-3, NIR, narrow NIR, water vapour,
# SWIR 1-2. render_tiles.s2_to_rgb reads indices 3, 2, 1 (red, green, blue),
# so those three columns are tuned to carry the visible colour; the other
# nine follow a plausible vegetation/soil/water spectral shape rather than
# sitting flat, so they don't look odd on their own if ever inspected.
#
#            coastal, blue,  green,  red, re1,  re2,  re3,   nir, nir_n,  wv, swir1, swir2
_S2_SPECTRA = {
    WATER_CLASS:               (250, 300, 140,  70,  60,  55,  50,   40,   38, 180,   25,   20),
    TREES_CLASS:               (140, 110, 330,  90, 250, 520, 680, 1450, 1500, 260,  550,  320),
    FLOODED_VEG_CLASS:         (200, 280, 310, 110, 230, 380, 520,  850,  880, 270,  380,  240),
    5:                         (260, 210, 520, 430, 560, 780, 920, 1750, 1800, 300,  880,  600),  # crops
    sorted(DISTURBANCE_CLASSES)[-1]:
                               (620, 130, 350, 950,1000,1080,1140, 1250, 1280, 420, 1550, 1380),  # bare/cleared
}
_S2_DEFAULT_SPECTRUM = (300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300)

# Backscatter-like base level per class for the synthetic SAR pair (band 0
# stands in for VV). Real SAR looks nothing like optical: water is a dark,
# specular surface; cleared/bare ground is rough and backscatters strongly;
# flooded vegetation often backscatters *more* than either, from double
# bounce between the water surface and standing trunks/stems.
_SAR_BASE = {
    WATER_CLASS: 0.05,
    TREES_CLASS: 0.35,
    FLOODED_VEG_CLASS: 0.45,
    5: 0.25,  # crops
    sorted(DISTURBANCE_CLASSES)[-1]: 0.55,  # bare/cleared
}
_SAR_DEFAULT_BASE = 0.30

_S2_NOISE_STD = 70.0  # mild per-pixel texture on a 0-3000 scale


def _seed_for(asset_id):
    return int(hashlib.sha256(asset_id.encode("utf-8")).hexdigest()[:8], 16)


def _bands_from_lulc(lulc, rng):
    """Paint a 12-band synthetic S2 stack from a class map, plus texture."""
    table = np.array(
        [_S2_SPECTRA.get(class_id, _S2_DEFAULT_SPECTRUM)
         for class_id in range(10)],  # LULC_CLASSES has ids 0-9
        dtype=np.float32,
    )
    bands = table[lulc].transpose(2, 0, 1).copy()  # (H, W, 12) -> (12, H, W)
    noise = rng.normal(0.0, _S2_NOISE_STD, size=bands.shape).astype(np.float32)
    return np.clip(bands + noise, 0.0, 3000.0).astype(np.float32)


def _sar_from_lulc(lulc, rng):
    """Paint a 2-band synthetic SAR stack from a class map, with speckle."""
    base_table = np.array(
        [_SAR_BASE.get(class_id, _SAR_DEFAULT_BASE) for class_id in range(10)],
        dtype=np.float32,
    )
    base = base_table[lulc]  # (H, W)

    # Multiplicative speckle: mean-1 gamma noise (4 looks), the textured,
    # grainy look real SAR has instead of flat colour blocks.
    speckle_vv = rng.gamma(shape=4.0, scale=0.25, size=lulc.shape).astype(np.float32)
    speckle_vh = rng.gamma(shape=4.0, scale=0.25, size=lulc.shape).astype(np.float32)

    vv = np.clip(base * speckle_vv, 0.0, 1.0)
    # VH (cross-pol) reads darker than VV everywhere, water darkest of all.
    vh = np.clip(base * 0.5 * speckle_vh, 0.0, 1.0)
    return np.stack([vv, vh], axis=0).astype(np.float32)


def synthetic_site_arrays(asset_id):
    """Build a plausible, deterministic before/after pair for one site."""
    rng = np.random.RandomState(_seed_for(asset_id))

    lulc_t0 = np.full((TILE_SIZE, TILE_SIZE), TREES_CLASS, dtype=np.int64)
    lulc_t0[:40, :] = WATER_CLASS
    lulc_t0[rng.rand(TILE_SIZE, TILE_SIZE) < 0.12] = 5  # scattered crops

    # An existing pit, yard, or cleared patch, so baseline_disturbed_ha is
    # never zero. Without this, every site's t0 land cover is water/trees/
    # crops only, compute_footprint_growth's baseline_ha is 0 for all twelve
    # sites, and it falls back to its "no baseline" sentinel of growth_pct =
    # 100.0 -- a constant, not a measurement. Sized (comparable to the new
    # clearing below, not a token few pixels) and placed per site, seeded
    # from the asset id like everything else here, so growth_pct becomes a
    # genuine site-varying ratio instead of a universal ceiling.
    #
    # Confined to the left half of the tile while the new clearing below is
    # confined to the right half: two independently-sized random rectangles
    # would otherwise sometimes land on top of each other, and a new clearing
    # that lands entirely inside the existing patch reports zero growth --
    # not wrong, but it would make several of the twelve sites zero for no
    # reason a reader could see. The column split guarantees every site gets
    # a genuine, nonzero, site-varying ratio.
    existing_h = 20 + rng.randint(0, 70)
    existing_w = 20 + rng.randint(0, 70)
    existing_top = 40 + rng.randint(0, TILE_SIZE - existing_h - 40)
    existing_left = rng.randint(0, TILE_SIZE // 2 - existing_w)
    lulc_t0[existing_top:existing_top + existing_h,
            existing_left:existing_left + existing_w] = sorted(DISTURBANCE_CLASSES)[-1]

    lulc_t1 = lulc_t0.copy()

    # A rectangular clearing whose size and position vary by site, confined
    # to the right half of the tile (see the existing-patch comment above).
    height = 20 + rng.randint(0, 70)
    width = 20 + rng.randint(0, 70)
    top = 40 + rng.randint(0, TILE_SIZE - height - 40)
    left = TILE_SIZE // 2 + rng.randint(0, TILE_SIZE // 2 - width)
    lulc_t1[top:top + height, left:left + width] = sorted(DISTURBANCE_CLASSES)[-1]

    # Occasional flooding, deterministic per site.
    if rng.rand() < 0.4:
        flood_height = 10 + rng.randint(0, 30)
        lulc_t1[40:40 + flood_height, :] = FLOODED_VEG_CLASS

    s2_t0 = _bands_from_lulc(lulc_t0, rng)
    s2_t1 = _bands_from_lulc(lulc_t1, rng)
    sar = _sar_from_lulc(lulc_t1, rng)

    return {"s2_t0": s2_t0, "s2_t1": s2_t1, "lulc_t0": lulc_t0,
            "lulc_t1": lulc_t1, "sar": sar}
