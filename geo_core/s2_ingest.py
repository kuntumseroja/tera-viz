"""Generic Sentinel-2 L2A tile ingestion from the Element84 earth-search STAC
catalog.

Shared so more than one consumer can use one downloader. Domain-free: callers
supply the point, the date range, and the output path.
"""
import os

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.windows import from_bounds

from geo_core.geo_utils import latlon_to_utm

BAND_KEYS = [
    "coastal", "blue", "green", "red", "rededge1", "rededge2",
    "rededge3", "nir", "nir08", "nir09", "swir16", "swir22",
]
BAND_NAMES = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]

TILE_SIZE = 224
PIXEL_RES = 10
TILE_EXTENT = TILE_SIZE * PIXEL_RES
MAX_CLOUD_COVER = 15


def _widen_to_full_year(date_range):
    """Return the calendar year(s) spanning `date_range`, or None if that is
    the identical window (nothing to widen to).

    Used only as a last resort, after even a relaxed cloud threshold finds
    nothing in the originally planned window. Widening the *date* range finds
    a genuinely less-cloudy scene more often than relaxing the *cloud*
    threshold further would: it searches more real acquisitions instead of
    just lowering the bar on the same handful already searched. A short
    baseline window (e.g. "2023-06-01/2023-12-31") sitting inside one
    persistently cloudy half-year is exactly the case this exists for -- the
    surrounding full year has months the original window never looked at.
    """
    start, end = date_range.split("/")
    widened = f"{start[:4]}-01-01/{end[:4]}-12-31"
    return None if widened == date_range else widened


def search_sentinel2(client, lat, lon, date_range, max_cloud):
    """Search for least-cloudy Sentinel-2 L2A scene covering a point.

    Falls back twice when the planned window comes up empty: first on cloud
    cover (30%, same as always), then -- only if that also finds nothing --
    on the date window itself, widened to the full calendar year(s)
    `date_range` sits inside (see `_widen_to_full_year`). The widen step only
    ever runs when both prior searches returned zero items, so a site whose
    planned window already succeeds is never affected by it.
    """
    point = {"type": "Point", "coordinates": [lon, lat]}

    def _search(window, cloud):
        search = client.search(
            collections=["sentinel-2-l2a"], intersects=point, datetime=window,
            query={"eo:cloud_cover": {"lt": cloud}}, max_items=20,
        )
        return list(search.items())

    items = _search(date_range, max_cloud)
    if not items:
        print(f"  WARNING: No scenes found with <{max_cloud}% cloud. Trying 30%...")
        items = _search(date_range, 30)
    if not items:
        widened = _widen_to_full_year(date_range)
        if widened:
            print(f"  WARNING: No scenes in {date_range} at any cloud cover up to "
                  f"30%. Trying the full year {widened} at <30%...")
            items = _search(widened, 30)
    if not items:
        print("  ERROR: No scenes found at all.")
        return None
    best = min(items, key=lambda x: x.properties.get("eo:cloud_cover", 100))
    print(f"  Best scene: {best.id} | Cloud: {best.properties.get('eo:cloud_cover', '?')}% | Date: {best.datetime}")
    return best


def _acquisition_date(item):
    """The scene's real capture date, as a short ISO date string ("2023-08-15"),
    or None when the STAC item carries no datetime at all."""
    dt = getattr(item, "datetime", None)
    return dt.date().isoformat() if dt is not None else None


def download_tile(item, lat, lon, output_path):
    """Download 224x224 12-band GeoTIFF centered on (lat, lon).

    Returns the output path on success, or None if no bands could be read.
    """
    utm_epsg, center_x, center_y = latlon_to_utm(lat, lon)
    half = TILE_EXTENT / 2.0
    xmin, xmax = center_x - half, center_x + half
    ymin, ymax = center_y - half, center_y + half

    all_bands = np.zeros((len(BAND_KEYS), TILE_SIZE, TILE_SIZE), dtype=np.int16)
    success_count = 0

    for i, band_key in enumerate(BAND_KEYS):
        asset = item.assets.get(band_key)
        if asset is None:
            print(f"    SKIP: Band '{band_key}' unavailable")
            continue
        with rasterio.open(asset.href) as src:
            src_epsg = src.crs.to_epsg() if src.crs else None
            if src_epsg and src_epsg != utm_epsg:
                t = Transformer.from_crs(f"EPSG:{utm_epsg}", f"EPSG:{src_epsg}", always_xy=True)
                bxmin, bymin = t.transform(xmin, ymin)
                bxmax, bymax = t.transform(xmax, ymax)
            else:
                bxmin, bymin, bxmax, bymax = xmin, ymin, xmax, ymax

            window = from_bounds(bxmin, bymin, bxmax, bymax, src.transform)
            data = src.read(
                1, window=window, out_shape=(TILE_SIZE, TILE_SIZE),
                resampling=Resampling.bilinear, boundless=True, fill_value=0,
            )
            all_bands[i] = data.astype(np.int16)
            success_count += 1

    if success_count == 0:
        print("  FAILED: No bands downloaded.")
        return None

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    profile = {
        "driver": "GTiff", "dtype": "int16", "width": TILE_SIZE, "height": TILE_SIZE,
        "count": len(BAND_KEYS), "crs": CRS.from_epsg(utm_epsg),
        "transform": transform_from_bounds(xmin, ymin, xmax, ymax, TILE_SIZE, TILE_SIZE),
        "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(all_bands)
        for idx, name in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(idx, name)
        # Written into the GeoTIFF's own tags so the acquisition date travels
        # with the pixels through every later copy or reread, rather than
        # living in a second file that could drift out of sync with this one.
        acquisition_date = _acquisition_date(item)
        if acquisition_date:
            dst.update_tags(acquisition_date=acquisition_date)
    print(f"    SAVED: {output_path}")
    return output_path


STAC_URL = "https://earth-search.aws.element84.com/v1"


def fetch_s2_tile(lat, lon, date_range, output_path, max_cloud=MAX_CLOUD_COVER):
    """Search, download, and write one 12-band Sentinel-2 tile.

    Returns the output path, or None when no usable scene exists for the
    point and date range. Returning None rather than raising lets a batch
    run lose one site without losing the rest.
    """
    from pystac_client import Client

    client = Client.open(STAC_URL)
    item = search_sentinel2(client, lat, lon, date_range, max_cloud)
    if item is None:
        return None
    return download_tile(item, lat, lon, output_path)
