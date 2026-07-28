import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_bounds as transform_from_bounds

from geo_core import sar_ingest
from geo_core.sar_ingest import download_s1_tile, fetch_sar_tile


def test_fetch_sar_tile_returns_none_when_no_scene_found():
    """
    fetch_sar_tile returns None when no usable scene exists, not False.

    Callers in the data pipeline store this return value as a file path
    in a dict alongside Sentinel-2 tile paths. If the return value were a
    bool (True/False), callers would silently receive bool instead of path,
    breaking os.path.exists() checks downstream. Returning None (falsy) and
    a path string (truthy) preserves the existing truthiness-based error
    handling in legacy callers while fixing the path-based pipeline.
    """
    with patch("geo_core.sar_ingest.search_sentinel1", return_value=None):
        result = fetch_sar_tile(lat=0.0, lon=0.0, date_range="2023/2024", output_path="/tmp/test.tif")
        assert result is None


def test_download_s1_tile_returns_none_when_no_bands_read(tmp_path):
    """
    download_s1_tile returns None (not False) when neither VV nor VH band
    could be read from the scene item.

    fetch_imagery counts missing tiles with `path is None`, not truthiness.
    A regression back to returning False here would still be falsy in an
    `if` check but would fail an `is None` comparison, silently breaking
    that count while every truthiness-based check kept passing.
    """
    item = SimpleNamespace(assets={})  # neither "vv" nor "vh" present

    result = download_s1_tile(item, lat=0.0, lon=0.0, output_path=str(tmp_path / "out.tif"))

    assert result is None


def test_download_s1_tile_returns_output_path_on_success(tmp_path, monkeypatch):
    """
    download_s1_tile returns the output path (not True) once at least one
    band was read and the file written.

    Same rationale as the failure-path test above: fetch_imagery relies on
    `path is None` to count misses, so a regression to returning True on
    success would pass any truthy check while breaking that count and
    corrupting the path dict handed to the rest of the pipeline.
    """
    fake_href = "mem://fake-vv-band"
    output_path = str(tmp_path / "out.tif")

    class FakeSrc:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def get_gcps(self):
            return [], None

    class FakeVRT:
        def __init__(self, *args, **kwargs):
            self.transform = transform_from_bounds(-1, -1, 1, 1, 224, 224)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def read(self, band, window=None, out_shape=None, resampling=None):
            return np.ones(out_shape, dtype=np.float32)

    original_rasterio_open = rasterio.open

    def fake_rasterio_open(path, *args, **kwargs):
        if path == fake_href:
            return FakeSrc()
        return original_rasterio_open(path, *args, **kwargs)

    monkeypatch.setattr(sar_ingest.rasterio, "open", fake_rasterio_open)
    monkeypatch.setattr(sar_ingest, "WarpedVRT", FakeVRT)

    item = SimpleNamespace(assets={"vv": SimpleNamespace(href=fake_href)})  # "vh" missing

    result = download_s1_tile(item, lat=0.0, lon=0.0, output_path=output_path)

    assert result == output_path
    assert os.path.exists(output_path)
