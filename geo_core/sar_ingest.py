#!/usr/bin/env python3
"""
Download a Sentinel-1 GRD (VV/VH) tile for a point of interest, matching the
same 224x224 @ 10m grid used for Sentinel-2 tiles. This is a real SAR
source, as opposed to SAR synthesized from optical imagery, which preserves
the "works through cloud cover" value that synthetic SAR cannot offer.
"""
import os

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

from geo_core.geo_utils import latlon_to_utm

TILE_SIZE = 224
PIXEL_RES = 10
TILE_EXTENT = TILE_SIZE * PIXEL_RES
BAND_KEYS = ["vv", "vh"]
BAND_NAMES = ["VV", "VH"]


def search_sentinel1(client, lat, lon, date_range):
    """Search for the most recent Sentinel-1 GRD scene covering a point."""
    point = {"type": "Point", "coordinates": [lon, lat]}
    search = client.search(
        collections=["sentinel-1-grd"], intersects=point, datetime=date_range, max_items=10,
    )
    items = list(search.items())
    if not items:
        print(f"  ERROR: No Sentinel-1 GRD scenes found for {date_range}.")
        return None
    best = max(items, key=lambda x: x.datetime)  # most recent
    print(f"  Best scene: {best.id} | Date: {best.datetime}")
    return best


def _acquisition_date(item):
    """The scene's real capture date, as a short ISO date string ("2023-08-15"),
    or None when the STAC item carries no datetime at all."""
    dt = getattr(item, "datetime", None)
    return dt.date().isoformat() if dt is not None else None


def download_s1_tile(item, lat, lon, output_path):
    """
    Download a 224x224 2-band (VV/VH) GeoTIFF centered on (lat, lon).

    Element84's sentinel-1-grd assets are raw, un-orthorectified GRD products
    georeferenced only by ground-control points (no embedded CRS/affine
    transform) — unlike the Sentinel-2 COGs, which are already in a standard
    CRS. Each asset is opened inside a GCP-based WarpedVRT to reproject it
    into the site's UTM grid before the windowed read. The bucket is public
    but requires AWS_NO_SIGN_REQUEST to avoid rasterio trying (and failing)
    to sign the S3 request with absent credentials.

    Returns the output path on success, or None if no bands could be read.
    """
    utm_epsg, center_x, center_y = latlon_to_utm(lat, lon)
    half = TILE_EXTENT / 2.0
    xmin, xmax = center_x - half, center_x + half
    ymin, ymax = center_y - half, center_y + half

    all_bands = np.zeros((len(BAND_KEYS), TILE_SIZE, TILE_SIZE), dtype=np.float32)
    success_count = 0

    with rasterio.Env(AWS_NO_SIGN_REQUEST="YES"):
        for i, band_key in enumerate(BAND_KEYS):
            asset = item.assets.get(band_key)
            if asset is None:
                print(f"    SKIP: Band '{band_key}' unavailable")
                continue
            with rasterio.open(asset.href) as src:
                gcps, gcp_crs = src.get_gcps()
                with WarpedVRT(
                    src, src_crs=gcp_crs, crs=CRS.from_epsg(utm_epsg),
                    resampling=Resampling.bilinear,
                ) as vrt:
                    window = from_bounds(xmin, ymin, xmax, ymax, vrt.transform)
                    data = vrt.read(
                        1, window=window, out_shape=(TILE_SIZE, TILE_SIZE),
                        resampling=Resampling.bilinear,
                    )
                    all_bands[i] = data.astype(np.float32)
                    success_count += 1
                    print(f"    Band {BAND_NAMES[i]}: range=[{data.min():.4f}, {data.max():.4f}]")

    if success_count == 0:
        print("  FAILED: No SAR bands downloaded.")
        return None

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    profile = {
        "driver": "GTiff", "dtype": "float32", "width": TILE_SIZE, "height": TILE_SIZE,
        "count": len(BAND_KEYS), "crs": CRS.from_epsg(utm_epsg),
        "transform": transform_from_bounds(xmin, ymin, xmax, ymax, TILE_SIZE, TILE_SIZE),
        "compress": "deflate", "tiled": True, "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(all_bands)
        for idx, name in enumerate(BAND_NAMES, start=1):
            dst.set_band_description(idx, name)
        # Same tag geo_core.s2_ingest.download_tile writes, so a caller reading
        # either kind of tile back looks in exactly one place for its date.
        acquisition_date = _acquisition_date(item)
        if acquisition_date:
            dst.update_tags(acquisition_date=acquisition_date)
    print(f"    SAVED: {output_path}")
    return output_path


def fetch_sar_tile(lat, lon, date_range, output_path):
    """Search, download, and write one 2-band Sentinel-1 tile.

    Returns the output path, or None when no usable scene exists for the
    point and date range. Returning None rather than raising lets a batch
    run lose one site without losing the rest.
    """
    client = Client.open("https://earth-search.aws.element84.com/v1")
    item = search_sentinel1(client, lat, lon, date_range)
    if item is None:
        return None
    return download_s1_tile(item, lat, lon, output_path)
