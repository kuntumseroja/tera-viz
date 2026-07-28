import os

import numpy as np
import pytest
from PIL import Image

from dsi_command_center.core.lulc import LULC_CLASSES
from dsi_command_center.pipeline import render_tiles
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


def test_class_9_palette_colour_no_longer_reads_as_snow():
    """Class 9 used to be near-white (244, 244, 244), which is exactly what
    made the classification maps look like snowfields at these equatorial
    sites. It must now read as bare/spoil, not snow, and stay visually
    distinct from every other class -- including class 8 (Bare Ground), the
    other bare-ground-family colour it sits next to in the legend."""
    old_snow_white = (244, 244, 244)
    assert LULC_PALETTE[9] != old_snow_white
    assert LULC_PALETTE[9] != LULC_PALETTE[8]
    for class_id, rgb in LULC_PALETTE.items():
        if class_id != 9:
            assert rgb != LULC_PALETTE[9]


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


def _cloudy_channel(rng, size=64):
    """A synthetic channel shaped like the real cloudy scenes this fix
    targets: ~75% land clustered in a narrow low range, ~25% cloud in a
    much brighter, wide range -- reproducing the real measurement (red p2=149,
    p50=320, p98=7740 on IMIP Morowali) where the 98th percentile sits at
    cloud brightness, not land brightness."""
    n = size * size
    land = rng.normal(320, 40, size=int(n * 0.75))
    cloud = rng.normal(6000, 1200, size=n - land.size)
    values = np.clip(np.concatenate([land, cloud]), 0, None)
    rng.shuffle(values)
    return values.reshape(size, size).astype(np.float32)


def _clear_channel(rng, size=64):
    """A synthetic channel shaped like a genuinely clear scene: one smooth
    distribution, no separate bright population (reproducing the real
    measurement on Adaro Tabalong, where p98 is only ~3x p50, not ~24x)."""
    return np.clip(rng.normal(650, 200, size=(size, size)), 0, None).astype(np.float32)


def test_cloudy_channel_stretches_brighter_than_the_naive_percentile_stretch():
    """The bug: on a cloudy scene, a plain 2nd-98th percentile stretch sets
    the ceiling at cloud brightness and crushes land into near-black. The
    fix must make land visibly brighter than that naive stretch would."""
    rng = np.random.default_rng(0)
    channel = _cloudy_channel(rng)

    fixed = render_tiles._normalize(channel)

    low, high = np.percentile(channel, 2), np.percentile(channel, 98)
    naive = np.clip((channel - low) / (high - low), 0.0, 1.0)

    land_mask = channel < 1000  # comfortably below the cloud cluster
    assert fixed[land_mask].mean() > naive[land_mask].mean() * 1.5


def test_clear_channel_stretch_is_unchanged_from_the_naive_percentile_stretch():
    """A genuinely clear scene (Adaro Tabalong) must not be washed out or
    falsely brightened: its own p98 already sits inside the cloud-outlier
    fence, so the new stretch must be byte-identical to the old one."""
    rng = np.random.default_rng(1)
    channel = _clear_channel(rng)

    fixed = render_tiles._normalize(channel)

    low, high = np.percentile(channel, 2), np.percentile(channel, 98)
    naive = np.clip((channel - low) / (high - low), 0.0, 1.0)

    np.testing.assert_array_equal(fixed, naive)


def test_s2_to_rgb_is_deterministic():
    """Two renders of the same tile must be byte-identical -- the wall's
    build artifact is diffed against a committed golden file, so any
    nondeterminism in the stretch would make every rebuild spuriously
    differ from it."""
    rng = np.random.default_rng(2)
    tile = rng.random((12, SIZE, SIZE)).astype(np.float32) * 3000
    first = s2_to_rgb(tile)
    second = s2_to_rgb(tile.copy())
    np.testing.assert_array_equal(first, second)


def test_almost_entirely_cloud_channel_does_not_crash_or_invert():
    """A near-total whiteout has too little land to anchor a fence away from
    cloud brightness -- degrading toward the old crushed-dark behaviour is
    acceptable (see _cloud_resistant_ceiling's docstring), but it must still
    produce a finite, correctly-ordered (brighter input -> brighter or equal
    output) image rather than crashing or inverting."""
    rng = np.random.default_rng(3)
    n = SIZE * SIZE
    land = rng.normal(320, 40, size=int(n * 0.05))
    cloud = rng.normal(6000, 1200, size=n - land.size)
    channel = np.clip(np.concatenate([land, cloud]), 0, None).reshape(SIZE, SIZE).astype(np.float32)

    result = render_tiles._normalize(channel)
    assert np.isfinite(result).all()
    assert result.min() >= 0.0 and result.max() <= 1.0
    # Brightest input pixel must not render darker than the dimmest.
    assert result.flat[np.argmax(channel)] >= result.flat[np.argmin(channel)]


def test_lulc_to_rgb_maps_each_class_to_its_palette_colour():
    lulc = np.zeros((2, 2), dtype=np.int64)
    lulc[0, 0] = 1  # water
    lulc[1, 1] = 8  # bare ground
    rgb = lulc_to_rgb(lulc)

    assert tuple(rgb[0, 0]) == LULC_PALETTE[1]
    assert tuple(rgb[1, 1]) == LULC_PALETTE[8]


def test_sar_to_rgb_produces_equal_rgb_channels():
    """Greyscale means all three channels carry the same value per pixel, not
    just that the image happens to be shaped and typed like one."""
    sar = np.random.rand(2, SIZE, SIZE).astype(np.float32)
    rgb = sar_to_rgb(sar)
    assert rgb.shape == (SIZE, SIZE, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
    np.testing.assert_array_equal(rgb[..., 1], rgb[..., 2])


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


def test_change_overlay_does_not_mutate_the_caller_base_image():
    """Callers reuse the base image for more than one tile, so mutating it
    would corrupt the others."""
    base = np.full((4, 4, 3), 100, dtype=np.uint8)
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    original = base.copy()

    change_overlay(base, mask)

    np.testing.assert_array_equal(base, original)


def test_write_png_writes_a_square_image_at_the_requested_size(tmp_path):
    path = write_png(np.zeros((SIZE, SIZE, 3), dtype=np.uint8),
                     str(tmp_path / "tile.png"), size=64)
    assert os.path.exists(path)
    with Image.open(path) as img:
        assert img.size == (64, 64)


def test_write_png_with_no_directory_component_does_not_crash(tmp_path, monkeypatch):
    """A path with no directory component must not crash the writer."""
    monkeypatch.chdir(tmp_path)
    path = write_png(np.zeros((SIZE, SIZE, 3), dtype=np.uint8), "bare_tile.png")
    assert os.path.exists(path)
    assert os.path.exists(tmp_path / "bare_tile.png")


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


def test_render_site_tiles_writes_a_classification_tile_when_lulc_is_present(tmp_path):
    """The wall's satellite/classification pair (build_scenes._uc2_pairs)
    needs a fifth kind alongside the original four: the model's own
    land-cover map of the same scene, painted with lulc_to_rgb."""
    tiles_dir = tmp_path / "tiles"
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "sar": np.random.rand(2, SIZE, SIZE).astype(np.float32),
        "change_mask": np.zeros((SIZE, SIZE), dtype=bool),
        "lulc": np.random.randint(0, 10, size=(SIZE, SIZE)),
    }
    result = render_site_tiles("kideco_paser", arrays, str(tiles_dir))

    assert set(result) == {"optical_before", "optical_after", "sar", "change",
                           "classification"}
    assert os.path.exists(tmp_path / result["classification"])


def test_render_site_tiles_omits_classification_when_lulc_is_absent(tmp_path):
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": None, "sar": None, "change_mask": None,
    }
    result = render_site_tiles("site_e", arrays, str(tmp_path / "tiles"))
    assert "classification" not in result


def test_render_site_tiles_omits_kinds_whose_source_is_missing(tmp_path):
    """A site with no SAR scene gets no SAR tile, not a broken image path."""
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": None, "sar": None, "change_mask": None,
    }
    result = render_site_tiles("site_a", arrays, str(tmp_path / "tiles"))
    assert set(result) == {"optical_before"}


def test_render_site_tiles_omits_only_the_missing_source(tmp_path):
    """A single missing source (sar here) should omit only that kind, while
    the other three kinds still render normally."""
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "sar": None,
        "change_mask": np.zeros((SIZE, SIZE), dtype=bool),
    }
    result = render_site_tiles("site_c", arrays, str(tmp_path / "tiles"))
    assert set(result) == {"optical_before", "optical_after", "change"}
    assert "sar" not in result


def test_render_site_tiles_omits_change_when_s2_t1_is_missing(tmp_path):
    """A change mask is meaningless without the image it overlays, so the
    change tile must be skipped (not crash) when s2_t1 is None even though
    change_mask is present."""
    arrays = {
        "s2_t0": np.random.rand(12, SIZE, SIZE).astype(np.float32) * 3000,
        "s2_t1": None,
        "sar": np.random.rand(2, SIZE, SIZE).astype(np.float32),
        "change_mask": np.ones((SIZE, SIZE), dtype=bool),
    }
    result = render_site_tiles("site_d", arrays, str(tmp_path / "tiles"))
    assert set(result) == {"optical_before", "sar"}
    assert "change" not in result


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
