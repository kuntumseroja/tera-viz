#!/usr/bin/env python3
"""
Download bitemporal Sentinel-2 L2A tiles (T0 baseline, T1 current) for every
DSI_SITES site, plus a current-date Sentinel-1 GRD tile for the concession-
compliance use case. Sentinel-2 band pull/reprojection logic is ported
verbatim from pln_demo/download_indonesia_data.py (search_sentinel2,
download_tile) and looped over two date ranges instead of one.
"""
import os

from pystac_client import Client

from dsi_demo.dsi_config import DSI_SITES, DSI_SITE_SLUGS
from geo_core.s2_ingest import MAX_CLOUD_COVER, download_tile, search_sentinel2
from geo_core.sar_ingest import fetch_sar_tile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "demo_data", "dsi")

DATE_RANGE_T0 = "2023-06-01/2023-12-31"  # baseline
DATE_RANGE_T1 = "2025-06-01/2026-06-30"  # current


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
