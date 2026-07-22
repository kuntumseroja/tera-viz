import geopandas as gpd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from dsi_demo.boundary_utils import rasterize_boundary_mask


def _write_test_boundary(tmp_path):
    # 10x10 grid, 1-unit pixels, origin at (0, 10): row 0 = y in [9, 10)
    polygon = Polygon([(0, 5), (5, 5), (5, 10), (0, 10)])  # top-left 5x5 block
    gdf = gpd.GeoDataFrame({"id": ["site_a"]}, geometry=[polygon], crs="EPSG:32748")
    geojson_path = tmp_path / "test_boundary.geojson"
    gdf.to_file(geojson_path, driver="GeoJSON")
    return str(geojson_path)


def test_rasterize_boundary_mask_covers_expected_pixels(tmp_path):
    geojson_path = _write_test_boundary(tmp_path)
    transform = from_origin(0, 10, 1, 1)

    mask = rasterize_boundary_mask(geojson_path, "site_a", transform, (10, 10))

    assert mask.shape == (10, 10)
    assert mask.dtype == bool
    assert mask[0:5, 0:5].all()
    assert not mask[5:10, 5:10].any()
    assert mask.sum() == 25


def test_rasterize_boundary_mask_raises_for_missing_id(tmp_path):
    geojson_path = _write_test_boundary(tmp_path)
    transform = from_origin(0, 10, 1, 1)

    with pytest.raises(ValueError, match="site_b"):
        rasterize_boundary_mask(geojson_path, "site_b", transform, (10, 10))
