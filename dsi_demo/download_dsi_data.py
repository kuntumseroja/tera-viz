#!/usr/bin/env python3
"""
Download bitemporal Sentinel-2 L2A tiles (T0 baseline, T1 current) for every
DSI_SITES site, plus a current-date Sentinel-1 GRD tile for the concession-
compliance use case. Sentinel-2 band pull/reprojection logic is ported
verbatim from pln_demo/download_indonesia_data.py (search_sentinel2,
download_tile) and looped over two date ranges instead of one.
"""
import os

import numpy as np
import rasterio
from pyproj import Transformer
from pystac_client import Client
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.windows import from_bounds

from dsi_demo.dsi_config import DSI_SITES, DSI_SITE_SLUGS
from dsi_demo.geo_utils import latlon_to_utm
from dsi_demo.sar_ingest import fetch_sar_tile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "demo_data", "dsi")

BAND_KEYS = [
    "coastal", "blue", "green", "red", "rededge1", "rededge2",
    "rededge3", "nir", "nir08", "nir09", "swir16", "swir22",
]
BAND_NAMES = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]

TILE_SIZE = 224
PIXEL_RES = 10
TILE_EXTENT = TILE_SIZE * PIXEL_RES
MAX_CLOUD_COVER = 15

DATE_RANGE_T0 = "2023-06-01/2023-12-31"  # baseline
DATE_RANGE_T1 = "2025-06-01/2026-06-30"  # current


def search_sentinel2(client, lat, lon, date_range, max_cloud):
    """Search for least-cloudy Sentinel-2 L2A scene covering a point."""
    point = {"type": "Point", "coordinates": [lon, lat]}
    search = client.search(
        collections=["sentinel-2-l2a"], intersects=point, datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_cloud}}, max_items=20,
    )
    items = list(search.items())
    if not items:
        print(f"  WARNING: No scenes found with <{max_cloud}% cloud. Trying 30%...")
        search = client.search(
            collections=["sentinel-2-l2a"], intersects=point, datetime=date_range,
            query={"eo:cloud_cover": {"lt": 30}}, max_items=20,
        )
        items = list(search.items())
    if not items:
        print("  ERROR: No scenes found at all.")
        return None
    best = min(items, key=lambda x: x.properties.get("eo:cloud_cover", 100))
    print(f"  Best scene: {best.id} | Cloud: {best.properties.get('eo:cloud_cover', '?')}% | Date: {best.datetime}")
    return best


def download_tile(item, lat, lon, output_path):
    """Download 224x224 12-band GeoTIFF centered on (lat, lon)."""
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
        return False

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
    print(f"    SAVED: {output_path}")
    return True


def main():
    print("=" * 70)
    print("  DSI Indonesia - Bitemporal Sentinel-2 + Sentinel-1 Downloader")
    print("=" * 70)

    client = Client.open("https://earth-search.aws.element84.com/v1")
    results = {}

    for site_name, info in DSI_SITES.items():
        slug = DSI_SITE_SLUGS[site_name]
        lat, lon = info["lat"], info["lon"]
        print(f"\n{'-' * 60}\n  Site: {site_name} ({info['region']})")

        for label, date_range in [("t0", DATE_RANGE_T0), ("t1", DATE_RANGE_T1)]:
            item = search_sentinel2(client, lat, lon, date_range, MAX_CLOUD_COVER)
            if item is None:
                results[f"{slug}_{label}"] = False
                continue
            out_path = os.path.join(OUTPUT_DIR, f"{slug}_{label}_s2l2a.tif")
            results[f"{slug}_{label}"] = download_tile(item, lat, lon, out_path)

        if info["type"] in ("Coal Mining Concession", "Oil Palm Estate"):
            s1_path = os.path.join(OUTPUT_DIR, f"{slug}_t1_s1grd.tif")
            results[f"{slug}_s1"] = fetch_sar_tile(lat, lon, DATE_RANGE_T1, s1_path)

    print(f"\n{'=' * 70}\n  DOWNLOAD SUMMARY")
    for key, ok in results.items():
        print(f"  [{'OK' if ok else 'FAILED':>6s}] {key}")
    print(f"  Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
