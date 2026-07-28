"""_read_acquisition_date / _acquisition_dates: reading the tag geo_core's
downloaders write into a tile's GeoTIFF, back out at build time -- and
handling its absence honestly for tiles fetched before that tag existed."""
import numpy as np
import rasterio
from rasterio.transform import from_bounds as transform_from_bounds

from dsi_command_center.pipeline import build


def _write_tile(path, tags=None):
    profile = {
        "driver": "GTiff", "dtype": "uint8", "width": 2, "height": 2, "count": 1,
        "crs": "EPSG:4326", "transform": transform_from_bounds(0, 0, 1, 1, 2, 2),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.zeros((1, 2, 2), dtype=np.uint8))
        if tags:
            dst.update_tags(**tags)


def test_reads_back_the_tag_geo_core_writes(tmp_path):
    path = str(tmp_path / "t0.tif")
    _write_tile(path, {"acquisition_date": "2023-08-15"})
    assert build._read_acquisition_date(path) == "2023-08-15"


def test_returns_none_for_a_file_with_no_acquisition_date_tag(tmp_path):
    """A tile fetched before geo_core started tagging scenes (32 of them,
    still on disk) has no such tag -- this must report that honestly as
    unknown, not raise or invent a date."""
    path = str(tmp_path / "legacy.tif")
    _write_tile(path, tags=None)
    assert build._read_acquisition_date(path) is None


def test_returns_none_for_a_missing_path(tmp_path):
    assert build._read_acquisition_date(str(tmp_path / "does-not-exist.tif")) is None


def test_returns_none_for_a_none_path():
    assert build._read_acquisition_date(None) is None


def test_acquisition_dates_maps_every_key_in_paths(tmp_path):
    t0 = str(tmp_path / "t0.tif")
    t1 = str(tmp_path / "t1.tif")
    _write_tile(t0, {"acquisition_date": "2023-08-15"})
    _write_tile(t1, {"acquisition_date": "2026-06-03"})

    dates = build._acquisition_dates({"t0": t0, "t1": t1, "sar": None})

    assert dates == {"t0": "2023-08-15", "t1": "2026-06-03", "sar": None}
