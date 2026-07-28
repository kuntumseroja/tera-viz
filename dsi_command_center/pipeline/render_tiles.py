"""Render the PNG imagery tiles the wall displays.

Everything the wall shows as a picture is written here, once, at build time.
The wall never renders imagery itself.
"""
import os

import numpy as np
from PIL import Image

from dsi_command_center.core.lulc import LULC_CLASSES

# Land-cover palette chosen for legibility on a dark #161616 wall at
# distance, not a scientific colormap.
LULC_PALETTE = {
    0: (22, 22, 22),      # No Data
    1: (69, 137, 255),    # Water
    2: (36, 161, 72),     # Trees
    3: (128, 187, 96),    # Grass
    4: (0, 125, 121),     # Flooded Vegetation
    5: (241, 194, 27),    # Crops
    6: (159, 132, 84),    # Scrub/Shrub
    7: (250, 77, 86),     # Built Area
    8: (198, 198, 198),   # Bare Ground
    9: (193, 68, 14),     # Bright bare surface (spoil, rock, or cloud) -- rust/laterite,
                           # not the near-white this used to be (that read as snow).
}

CHANGE_TINT = np.array([250, 77, 86], dtype=np.float32)  # support-error
CHANGE_ALPHA = 0.55

S2_RGB_BAND_INDICES = (3, 2, 1)  # red, green, blue within the 12-band stack


def _drop_batch(data):
    data = np.asarray(data)
    return data[0] if data.ndim == 4 else data


def _cloud_resistant_ceiling(channel, low, p98):
    """The stretch's upper bound: `p98`, unless bright cloud has pulled it
    well past what this channel's own histogram says its land plausibly
    reaches.

    This pipeline has no cloud mask to compute "land" from directly --
    Sentinel-2's scene-classification band would give one, but it is not
    among the bands this pipeline downloads, and fetching it is out of
    scope for this fix (see the module docstring). So "land" here is
    inferred from shape, not segmented: on every scene checked, cloud is a
    small, disproportionately bright population that barely reaches into
    the interquartile range (p25-p75), even when it dominates the very top
    of the histogram (p98). A clear scene's p98 sits close to that
    interquartile spread; a cloudy scene's does not.

    The classic Tukey extreme-outlier fence -- p75 plus 3x the
    interquartile range -- turns that shape difference into a threshold:
    a clear scene's real p98 falls inside its own fence (so `min` below
    picks p98 and the stretch this produces is byte-identical to the old
    single-percentile stretch), while a cloud-inflated p98 falls outside
    it, so the ceiling clips back to the fence instead. Cloud pixels above
    that ceiling still blow out to white (clipped to 1.0 by the caller) --
    cloud IS bright, and this does not hide that -- they just stop being
    the pixels that decide how dark the land underneath them renders.

    Degrades honestly, not perfectly, on a scene that is almost entirely
    cloud: with too little land left to anchor p25/p75 away from cloud
    brightness, the fence itself rises into cloud territory and the
    stretch reverts toward the old cloud-dictated darkness. There is no
    mask-free way to do better than that with so little land signal left.
    """
    p25, p75 = np.percentile(channel, [25, 75])
    fence = p75 + 3.0 * (p75 - p25)
    return fence if fence > low else p98


def _normalize(channel):
    """Scale to 0-1 using a cloud-resistant percentile stretch, tolerating a
    flat input.

    The lower bound is still the raw 2nd percentile -- cloud is a bright-end
    problem, it does not push the dark end of the histogram around. The
    upper bound comes from `_cloud_resistant_ceiling`; see that function for
    why and for its documented limits.
    """
    channel = np.asarray(channel)
    low, p98 = np.percentile(channel, [2, 98])
    high = min(p98, _cloud_resistant_ceiling(channel, low, p98))
    if high <= low:
        return np.zeros_like(channel, dtype=np.float32)
    return np.clip((channel - low) / (high - low), 0.0, 1.0)


def s2_to_rgb(tile, gamma=0.7):
    """True-colour composite from a 12-band Sentinel-2 stack."""
    data = _drop_batch(tile).astype(np.float32)
    channels = [_normalize(data[i]) ** gamma for i in S2_RGB_BAND_INDICES]
    return (np.stack(channels, axis=-1) * 255).astype(np.uint8)


def lulc_to_rgb(lulc):
    """Colour a 2D class map with the land-cover palette."""
    classes = np.asarray(lulc).astype(np.int64)
    rgb = np.zeros(classes.shape + (3,), dtype=np.uint8)
    for class_id in LULC_CLASSES:
        rgb[classes == class_id] = LULC_PALETTE[class_id]
    return rgb


def sar_to_rgb(sar):
    """Greyscale composite from a 2-band Sentinel-1 GRD stack."""
    data = _drop_batch(sar).astype(np.float32)
    grey = _normalize(data[0])
    return (np.stack([grey, grey, grey], axis=-1) * 255).astype(np.uint8)


def change_overlay(base_rgb, mask):
    """Tint the changed pixels of `base_rgb` without touching the rest.

    Never mutates `base_rgb`: both branches hand back a fresh array.
    """
    mask = np.asarray(mask).astype(bool)
    base = np.asarray(base_rgb)
    if not mask.any():
        return base.copy()

    result = base.astype(np.float32)  # astype always copies here (uint8 -> float32)
    result[mask] = (1 - CHANGE_ALPHA) * result[mask] + CHANGE_ALPHA * CHANGE_TINT
    return result.astype(np.uint8)


def write_png(rgb, output_path, size=512):
    """Write one square PNG, upscaled for a large display."""
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    image = image.resize((size, size), Image.NEAREST)
    image.save(output_path, format="PNG", optimize=True)
    return output_path


def render_site_tiles(asset_id, arrays, tiles_dir):
    """Write every available tile for one site.

    `arrays` may carry None for any source that could not be fetched or
    classified. Those kinds are omitted from the result, so the wall renders a
    labelled 'imagery unavailable' state rather than a broken image.

    `arrays["lulc"]` is the classification to render as a colour-coded map
    (the "classification" kind) -- callers pass the post-change map
    (`lulc_t1`) so it depicts the same scene and moment as `optical_after`,
    the tile the wall pairs it beside.

    Returned paths are relative to `tiles_dir`'s parent (e.g. "tiles/foo.png"),
    which is why `tiles_dir` is normalised before taking its basename: a
    trailing slash (or any other os.path oddity) would otherwise make
    os.path.basename return "" and silently corrupt every returned path.
    """
    tiles_dir_name = os.path.basename(os.path.normpath(tiles_dir))
    rendered = {}

    def emit(kind, rgb):
        filename = f"{asset_id}_{kind}.png"
        write_png(rgb, os.path.join(tiles_dir, filename))
        rendered[kind] = f"{tiles_dir_name}/{filename}"

    if arrays.get("s2_t0") is not None:
        emit("optical_before", s2_to_rgb(arrays["s2_t0"]))
    if arrays.get("s2_t1") is not None:
        emit("optical_after", s2_to_rgb(arrays["s2_t1"]))
    if arrays.get("sar") is not None:
        emit("sar", sar_to_rgb(arrays["sar"]))
    if arrays.get("change_mask") is not None and arrays.get("s2_t1") is not None:
        emit("change", change_overlay(s2_to_rgb(arrays["s2_t1"]), arrays["change_mask"]))
    if arrays.get("lulc") is not None:
        emit("classification", lulc_to_rgb(arrays["lulc"]))

    return rendered
