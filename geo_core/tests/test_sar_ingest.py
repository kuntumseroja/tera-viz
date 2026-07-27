import pytest
from unittest.mock import patch

from geo_core.sar_ingest import fetch_sar_tile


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
