"""File I/O helpers for the DSI demo: loads bitemporal GeoTIFF tensors and
rasterized boundary masks for a given DSI_SITES site."""
import os

import numpy as np
import rasterio
import torch

from dsi_demo.boundary_utils import rasterize_boundary_mask
from dsi_demo.dsi_config import DSI_SITES, DSI_SITE_SLUGS

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "demo_data", "dsi")
BOUNDARIES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boundaries")

BOUNDARY_FILE_BY_TYPE = {
    "Coal Mining Concession": "coal_concessions.geojson",
    "Oil Palm Estate": "cpo_estates.geojson",
    "Coal Export Port": "ports.geojson",
}


def _load_tensor(path):
    with rasterio.open(path) as src:
        data = src.read()
    return torch.tensor(data.astype(np.float32)).unsqueeze(0)


def load_bitemporal_tensors(site_name):
    """Load (t0_tensor, t1_tensor) 12-band Sentinel-2 GeoTIFFs for a site."""
    slug = DSI_SITE_SLUGS[site_name]
    t0_path = os.path.join(DATA_DIR, f"{slug}_t0_s2l2a.tif")
    t1_path = os.path.join(DATA_DIR, f"{slug}_t1_s2l2a.tif")
    return _load_tensor(t0_path), _load_tensor(t1_path)


def load_sar_tensor(site_name):
    """Load the current-date (T1) 2-band Sentinel-1 GRD GeoTIFF for a site."""
    slug = DSI_SITE_SLUGS[site_name]
    s1_path = os.path.join(DATA_DIR, f"{slug}_t1_s1grd.tif")
    return _load_tensor(s1_path)


def load_boundary_mask(site_name, out_shape=(224, 224)):
    """Rasterize the site's licensed boundary polygon onto the tile grid."""
    slug = DSI_SITE_SLUGS[site_name]
    info = DSI_SITES[site_name]
    boundary_file = BOUNDARY_FILE_BY_TYPE[info["type"]]
    geojson_path = os.path.join(BOUNDARIES_DIR, boundary_file)

    t0_path = os.path.join(DATA_DIR, f"{slug}_t0_s2l2a.tif")
    with rasterio.open(t0_path) as src:
        transform, crs = src.transform, src.crs

    return rasterize_boundary_mask(geojson_path, slug, transform, out_shape, dst_crs=crs)
