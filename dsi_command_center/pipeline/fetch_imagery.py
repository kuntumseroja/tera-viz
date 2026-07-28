"""Fetch bitemporal Sentinel-2 and current-date Sentinel-1 tiles for every
monitored asset.

A missing scene is recorded as None and the run continues. Losing one site to
cloud cover must never cost the wall its other eleven.
"""
import os

from geo_core.s2_ingest import fetch_s2_tile
from geo_core.sar_ingest import fetch_sar_tile

DATE_RANGE_T0 = "2023-06-01/2023-12-31"  # baseline
DATE_RANGE_T1 = "2025-06-01/2026-06-30"  # current


def tile_paths(data_dir, asset_id):
    """The three tile paths for one asset. The only place these names are built."""
    return {
        "t0": os.path.join(data_dir, f"{asset_id}_t0_s2l2a.tif"),
        "t1": os.path.join(data_dir, f"{asset_id}_t1_s2l2a.tif"),
        "sar": os.path.join(data_dir, f"{asset_id}_t1_s1grd.tif"),
    }


def _is_usable(path):
    """A tile is only trustworthy as "already fetched" if it has real bytes.

    A file left behind by a killed download can exist but be truncated (often
    zero-byte); treating that as complete would feed corrupt imagery into the
    analysis pipeline instead of retrying the fetch.
    """
    return os.path.exists(path) and os.path.getsize(path) > 0


def _fetch_one(asset, paths, date_range_t0, date_range_t1, skip_existing):
    resolved = {}

    for key, date_range in (("t0", date_range_t0), ("t1", date_range_t1)):
        path = paths[key]
        if skip_existing and _is_usable(path):
            resolved[key] = path
            continue
        print(f"  {asset.id} {key}: fetching Sentinel-2 for {date_range}")
        resolved[key] = fetch_s2_tile(asset.lat, asset.lon, date_range, path)

    sar_path = paths["sar"]
    if skip_existing and _is_usable(sar_path):
        resolved["sar"] = sar_path
    else:
        print(f"  {asset.id} sar: fetching Sentinel-1 for {date_range_t1}")
        resolved["sar"] = fetch_sar_tile(asset.lat, asset.lon, date_range_t1, sar_path)

    return resolved


def fetch_all(registry, data_dir, date_range_t0=DATE_RANGE_T0,
              date_range_t1=DATE_RANGE_T1, skip_existing=True, no_fetch=False):
    """Fetch every tile for every asset. Returns asset_id -> {t0, t1, sar}.

    With `no_fetch`, nothing is downloaded: whatever imagery is already on disk
    is used and everything else is reported missing. Scene downloads dominate
    this pipeline's wall-clock -- inference is minutes where fetching is hours --
    so being able to rebuild the wall from cached imagery, without re-running a
    long download, is worth a flag.
    """
    os.makedirs(data_dir, exist_ok=True)

    fetched = {}
    for asset in registry.assets.values():
        paths = tile_paths(data_dir, asset.id)
        if no_fetch:
            fetched[asset.id] = {
                key: (path if _is_usable(path) else None)
                for key, path in paths.items()
            }
            continue
        fetched[asset.id] = _fetch_one(
            asset, paths, date_range_t0, date_range_t1, skip_existing)

    missing = sum(1 for tiles in fetched.values() for path in tiles.values() if path is None)
    if missing:
        print(f"[fetch_imagery] {missing} tile(s) unavailable; those panels will "
              "render an 'imagery unavailable' state.")
    return fetched
