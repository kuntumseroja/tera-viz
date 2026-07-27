import os

import numpy as np
import pytest
from PIL import Image

from dsi_command_center.core.lulc import LULC_CLASSES
from dsi_command_center.pipeline.render_tiles import (
    LULC_PALETTE, change_overlay, lulc_to_rgb, render_site_tiles, s2_to_rgb,
    sar_to_rgb, write_png,
)

SIZE = 16


def test_palette_covers_every_lulc_class():
    assert set(LULC_PALETTE) == set(LULC_CLASSES)
    for rgb in LULC_PALETTE.values():
        assert len(rgb) == 3
        assert all(0 <= channel <= 255 for channel in rgb)


def test_s2_to_rgb_produces_a_uint8_image_from_a_12_band_tile():
    tile = np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000
    rgb = s2_to_rgb(tile)
    assert rgb.shape == (SIZE, SIZE, 3)
    assert rgb.dtype == np.uint8


def test_s2_to_rgb_accepts_a_leading_batch_dimension():
    tile = np.random.rand(1, 12, SIZE, SIZE).astype(np.float32) * 3000
    assert s2_to_rgb(tile).shape == (SIZE, SIZE, 3)


def test_s2_to_rgb_on_a_flat_tile_does_not_divide_by_zero():
    """A cloud-blanked or all-zero tile must render, not crash the batch."""
    rgb = s2_to_rgb(np.zeros((12, SIZE, SIZE), dtype=np.float32))
    assert rgb.shape == (SIZE, SIZE, 3)
    assert np.isfinite(rgb).all()


def test_lulc_to_rgb_maps_each_class_to_its_palette_colour():
    lulc = np.zeros((2, 2), dtype=np.int64)
    lulc[0, 0] = 1  # water
    lulc[1, 1] = 8  # bare ground
    rgb = lulc_to_rgb(lulc)

    assert tuple(rgb[0, 0]) == LULC_PALETTE[1]
    assert tuple(rgb[1, 1]) == LULC_PALETTE[8]


def test_sar_to_rgb_produces_a_greyscale_looking_image():
    sar = np.random.rand(2, SIZE, SIZE).astype(np.float32)
    rgb = sar_to_rgb(sar)
    assert rgb.shape == (SIZE, SIZE, 3)
    assert rgb.dtype == np.uint8


def test_change_overlay_tints_only_the_masked_pixels():
    base = np.full((4, 4, 3), 100, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True

    result = change_overlay(base, mask)
    assert tuple(result[0, 0]) != (100, 100, 100)
    assert tuple(result[3, 3]) == (100, 100, 100)


def test_change_overlay_with_an_empty_mask_returns_the_base_unchanged():
    base = np.full((4, 4, 3), 100, dtype=np.uint8)
    result = change_overlay(base, np.zeros((4, 4), dtype=bool))
    np.testing.assert_array_equal(result, base)


def test_write_png_writes_a_square_image_at_the_requested_size(tmp_path):
    path = write_png(np.zeros((SIZE, SIZE, 3), dtype=np.uint8),
                     str(tmp_path / "tile.png"), size=64)
    assert os.path.exists(path)
    with Image.open(path) as img:
        assert img.size == (64, 64)


def test_render_site_tiles_writes_all_four_kinds(tmp_path):
    tiles_dir = tmp_path / "tiles"
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "sar": np.random.rand(2, SIZE, SIZE).astype(np.float32),
        "change_mask": np.zeros((SIZE, SIZE), dtype=bool),
    }
    result = render_site_tiles("kideco_paser", arrays, str(tiles_dir))

    assert set(result) == {"optical_before", "optical_after", "sar", "change"}
    for relative in result.values():
        assert relative.startswith("tiles/")
        assert os.path.exists(tmp_path / relative)


def test_render_site_tiles_omits_kinds_whose_source_is_missing(tmp_path):
    """A site with no SAR scene gets no SAR tile, not a broken image path."""
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": None, "sar": None, "change_mask": None,
    }
    result = render_site_tiles("site_a", arrays, str(tmp_path / "tiles"))
    assert set(result) == {"optical_before"}


def test_render_site_tiles_relative_path_survives_a_trailing_slash(tmp_path):
    """tiles_dir with a trailing slash must not collapse the parent dirname."""
    tiles_dir = str(tmp_path / "tiles") + os.sep
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": None, "sar": None, "change_mask": None,
    }
    result = render_site_tiles("site_b", arrays, tiles_dir)
    assert result["optical_before"].startswith("tiles/")
    assert os.path.exists(tmp_path / result["optical_before"])
