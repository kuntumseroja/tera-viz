#!/usr/bin/env python3
"""
Generate synthetic demo data for the DSI use cases:
  - concession/estate/port boundary polygons (GeoJSON, stored in EPSG:4326),
    sized to fit inside each site's 2240m x 2240m Sentinel-2 tile
  - synthetic declared export volumes and 12-month historical monthly
    production/footprint time series

No real DSI data is used anywhere in this repo — these are placeholders for
demo purposes only, per the plan's confirmed scope.
"""
import json
import os

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon

from dsi_demo.dsi_config import DSI_SITES, DSI_SITE_SLUGS
from geo_core.geo_utils import latlon_to_utm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BOUNDARIES_DIR = os.path.join(SCRIPT_DIR, "boundaries")
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "demo_data", "dsi")

HALF_EXTENT_M = 600  # 1200m square boundary, centered in the 2240m tile,
                       # leaving margin for "outside boundary" disturbance


def _site_polygon_wgs84(site_info, half_extent_m=HALF_EXTENT_M):
    """Build a square boundary polygon in local UTM, sized in meters, then
    reproject to WGS84 for storage (GeoJSON convention)."""
    epsg, cx, cy = latlon_to_utm(site_info["lat"], site_info["lon"])
    utm_polygon = Polygon([
        (cx - half_extent_m, cy - half_extent_m),
        (cx + half_extent_m, cy - half_extent_m),
        (cx + half_extent_m, cy + half_extent_m),
        (cx - half_extent_m, cy + half_extent_m),
    ])
    to_wgs84 = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    wgs84_coords = [to_wgs84.transform(x, y) for x, y in utm_polygon.exterior.coords]
    return Polygon(wgs84_coords)


def _write_boundary_file(filename, site_names):
    slugs, polygons = [], []
    for name in site_names:
        slugs.append(DSI_SITE_SLUGS[name])
        polygons.append(_site_polygon_wgs84(DSI_SITES[name]))

    gdf = gpd.GeoDataFrame({"id": slugs, "name": site_names}, geometry=polygons, crs="EPSG:4326")
    os.makedirs(BOUNDARIES_DIR, exist_ok=True)
    out_path = os.path.join(BOUNDARIES_DIR, filename)
    gdf.to_file(out_path, driver="GeoJSON")
    print(f"  Wrote {out_path} ({len(site_names)} features)")


def _month_labels(start_year, start_month, count):
    labels = []
    y, m = start_year, start_month
    for _ in range(count):
        labels.append(f"{y}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return labels


def _synthetic_monthly_series(base_value, trend_per_month, months=12, seed=0):
    rng = np.random.default_rng(seed)
    labels = _month_labels(2025, 8, months)
    values = []
    for i in range(months):
        noise = rng.normal(0, base_value * 0.05)
        values.append(round(max(base_value + trend_per_month * i + noise, 0), 2))
    return [{"month": m, "value": v} for m, v in zip(labels, values)]


def _write_synthetic_export_data():
    declared_volumes = {
        "kideco_paser": 48000.0,
        "adaro_tabalong": 61000.0,
    }
    historical_monthly_footprint_ha = {
        "kideco_paser": _synthetic_monthly_series(base_value=4.0, trend_per_month=0.15, seed=1),
        "adaro_tabalong": _synthetic_monthly_series(base_value=5.2, trend_per_month=0.22, seed=2),
    }
    historical_monthly_stockpile_ha = {
        "tarahan_terminal": _synthetic_monthly_series(base_value=8.0, trend_per_month=-0.05, seed=3),
    }

    payload = {
        "declared_volumes": declared_volumes,
        "historical_monthly_footprint_ha": historical_monthly_footprint_ha,
        "historical_monthly_stockpile_ha": historical_monthly_stockpile_ha,
    }

    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, "synthetic_export_data.json")
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Wrote {out_path}")


def main():
    print("=" * 70)
    print("  DSI Synthetic Demo Data Generator")
    print("=" * 70)

    coal_sites = [n for n, i in DSI_SITES.items() if i["type"] == "Coal Mining Concession"]
    cpo_sites = [n for n, i in DSI_SITES.items() if i["type"] == "Oil Palm Estate"]
    port_sites = [n for n, i in DSI_SITES.items() if i["type"] == "Coal Export Port"]

    _write_boundary_file("coal_concessions.geojson", coal_sites)
    _write_boundary_file("cpo_estates.geojson", cpo_sites)
    _write_boundary_file("ports.geojson", port_sites)
    _write_synthetic_export_data()

    print("=" * 70)
    print("  Done.")


if __name__ == "__main__":
    main()
