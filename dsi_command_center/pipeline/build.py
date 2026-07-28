#!/usr/bin/env python3
"""Build the wall artifact.

    venv/bin/python -m dsi_command_center.pipeline.build --synthetic
    venv/bin/python -m dsi_command_center.pipeline.build --model-size base --timesteps 10

Synthetic mode needs no network, no GPU, and no model download. Default mode
fetches Sentinel-2 and Sentinel-1 imagery and runs TerraMind, which takes
minutes to hours depending on the device.
"""
import argparse
import json
import os
import sys

import numpy as np

from dsi_command_center.core import lulc
from dsi_command_center.core.corridor_graph import (
    active_hazards, coastal_susceptibility_score,
)
from dsi_command_center.core.registry import load_registry
from dsi_command_center.pipeline import build_scenes, fetch_imagery, render_tiles
from dsi_command_center.pipeline.analyze import (
    eo_signal_for_site, mask_unobserved_classes, observed_mask_from_stacks,
    port_metrics, site_change_metrics,
)
from dsi_command_center.pipeline.synthetic import synthetic_site_arrays
from dsi_command_center.usecases import uc1_disaster_corridor as uc1
from dsi_command_center.usecases import uc2_landuse_change as uc2
from dsi_command_center.usecases import uc3_port_bottleneck as uc3

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REGISTRY_DIR = os.path.join(PACKAGE_ROOT, "registry")
DEFAULT_OUT_DIR = os.path.join(PACKAGE_ROOT, "wall", "data")
DEFAULT_DATA_DIR = os.path.join(
    os.path.dirname(PACKAGE_ROOT), "demo_data", "dsi_command_center")


def _load_real_arrays(asset, paths, analyzer):
    """Load the fetched tiles for one asset and classify them with TerraMind."""
    import rasterio
    import torch

    def read(path):
        if path is None or not os.path.exists(path):
            return None
        with rasterio.open(path) as src:
            return src.read().astype(np.float32)

    s2_t0, s2_t1, sar = read(paths["t0"]), read(paths["t1"]), read(paths["sar"])
    if s2_t0 is None or s2_t1 is None:
        print(f"  {asset.id}: imagery unavailable, skipping inference")
        return {"s2_t0": s2_t0, "s2_t1": s2_t1, "sar": sar,
                "lulc_t0": None, "lulc_t1": None}

    lulc_t0, lulc_t1 = analyzer.classify_pair(
        torch.tensor(s2_t0).unsqueeze(0), torch.tensor(s2_t1).unsqueeze(0))
    return {"s2_t0": s2_t0, "s2_t1": s2_t1, "sar": sar,
            "lulc_t0": lulc_t0, "lulc_t1": lulc_t1}


def _read_acquisition_date(path):
    """The real capture date geo_core's downloaders write into a tile's own
    GeoTIFF tags (see s2_ingest.download_tile / sar_ingest.download_s1_tile),
    read back at build time.

    Returns None -- not a guess, not a fabricated date -- when the file is
    missing, or when it has no such tag at all: every tile fetched before
    this tag existed (this wall shipped 32 of them under the earlier
    pipeline) falls into the latter case. The wall shows that honestly as
    "date unknown" rather than silently leaving the date off or inventing
    one; re-downloading those 32 tiles just to backfill a tag is not worth
    the hours it would cost.
    """
    if path is None or not os.path.exists(path):
        return None
    import rasterio

    with rasterio.open(path) as src:
        return src.tags().get("acquisition_date")


def _acquisition_dates(paths):
    """One asset's t0/t1/sar acquisition dates, keyed the same way `paths`
    (fetch_imagery.tile_paths) already is."""
    return {key: _read_acquisition_date(path) for key, path in paths.items()}


# Registry AOIs are 2.4 km squares matched to the tile footprint, so no change
# can fall outside one. Passing None rather than an all-True mask keeps that
# honest: site_change_metrics reports excursion_pct as None (absent), and
# uc2.review_priority drops it from the weighted composite and renormalises
# the remaining weights, rather than pinning it to a computed zero that would
# make "high" mathematically unreachable. Supply real concession polygons
# here to make the metric measurable.
BOUNDARY_MASK = None

# There is no vehicle, queue, or approach-corridor detection anywhere in this
# pipeline. Passing None rather than a plausible-looking scalar keeps that
# honest: port_metrics reports access_exposure as None (absent), and
# uc3.bottleneck_score drops it from the weighted composite and renormalises
# the remaining weights. Supply a real access-exposure measurement here to
# make the component measurable.
ACCESS_EXPOSURE = None


def run(registry_dir, data_dir, out_dir, built_at, synthetic=False,
        model_size="base", timesteps=10, no_fetch=False):
    """Run the whole pipeline and write wall.json plus tiles into `out_dir`."""
    registry = load_registry(registry_dir)
    print(f"[build] registry {registry.hash} - {len(registry.assets)} assets, "
          f"{len(registry.corridors)} corridors")

    analyzer = None
    fetched = {}
    if not synthetic:
        from dsi_command_center.pipeline.analyze import CommandCenterAnalyzer

        fetched = fetch_imagery.fetch_all(registry, data_dir, no_fetch=no_fetch)
        analyzer = CommandCenterAnalyzer(model_size=model_size, timesteps=timesteps)

    tiles_dir = os.path.join(out_dir, "tiles")
    tiles_by_site = {}
    eo_signals_by_asset = {}
    uc2_entries = []
    port_lulc_by_asset = {}
    # Each land-cover class's share of every site's current (t1)
    # classification -- feeds the wall's legend, which shows only the
    # classes a scene actually contains, each with how much of the scene it
    # covers (dsi_command_center/core/lulc.class_shares).
    legend_by_site = {}
    # Each asset's t0/t1/sar acquisition dates (see _acquisition_dates),
    # stays empty in synthetic mode -- there is no real capture date for a
    # deterministic synthetic raster to report.
    dates_by_site = {}
    # Each asset's observed-coverage percentage: how much of its t0/t1 scenes
    # are real imagery rather than nodata/fill (see
    # analyze.observed_mask_from_stacks). A granule that misses part of an
    # AOI -- Taboneo Anchorage's tile was 46% nodata -- must never have that
    # unobserved region scored as if it were ground truth; this is what lets
    # the wall say so instead of silently presenting the gap as data.
    coverage_by_site = {}

    for asset in registry.assets.values():
        if synthetic:
            arrays = synthetic_site_arrays(asset.id)
        else:
            arrays = _load_real_arrays(asset, fetched[asset.id], analyzer)
            dates_by_site[asset.id] = _acquisition_dates(fetched[asset.id])

        lulc_t0, lulc_t1 = arrays.get("lulc_t0"), arrays.get("lulc_t1")
        s2_t0, s2_t1 = arrays.get("s2_t0"), arrays.get("s2_t1")
        change_mask = None
        observed = None

        if lulc_t0 is not None and lulc_t1 is not None:
            # A pixel only counts toward any figure below if it is genuinely
            # imaged at BOTH dates -- a change computed from one real date
            # and one fill-value date is not a measurement of anything (see
            # analyze.mask_unobserved_classes). Forcing the unobserved region
            # to class 0 ("No Data") here, once, is what keeps every
            # downstream consumer -- growth/pressure (via DISTURBANCE_CLASSES
            # already excluding class 0), the legend (via
            # core.lulc.class_shares already excluding class 0), and the
            # rendered classification tile -- honest without each of them
            # having to know about nodata individually.
            observed = observed_mask_from_stacks(s2_t0, s2_t1)
            coverage_by_site[asset.id] = round(float(observed.mean()) * 100, 1)
            lulc_t0 = mask_unobserved_classes(lulc_t0, observed)
            lulc_t1 = mask_unobserved_classes(lulc_t1, observed)

            metrics = site_change_metrics(
                lulc_t0, lulc_t1, BOUNDARY_MASK, observed_mask=observed)
            change_mask = metrics["new_disturbance_mask"]
            eo_signals_by_asset[asset.id] = eo_signal_for_site(lulc_t1, observed_mask=observed)
            legend_by_site[asset.id] = lulc.class_shares(lulc_t1)

            if asset.asset_type == "port":
                # Deferred to uc3_result_for below: coastal_susceptibility
                # depends on which scenario (if any) is active, so a port
                # can't be scored until we know that.
                port_lulc_by_asset[asset.id] = (lulc_t0, lulc_t1, observed)
            else:
                uc2_entries.append(uc2.score_site(asset, metrics, registry.economics))

        tiles_by_site[asset.id] = render_tiles.render_site_tiles(
            asset.id,
            {"s2_t0": s2_t0, "s2_t1": s2_t1,
             "sar": arrays.get("sar"), "change_mask": change_mask,
             # The masked lulc_t1 (unobserved pixels forced to class 0), so
             # the rendered classification tile itself shows "No Data"
             # (render_tiles.LULC_PALETTE's near-black) over a granule miss
             # instead of whatever class the model happened to guess for
             # fill input.
             "lulc": lulc_t1},
            tiles_dir)

    # A corridor inherits the strongest observed signal among its assets.
    eo_signals = {}
    for corridor in registry.corridors.values():
        signals = [eo_signals_by_asset.get(a, 0.0) for a in corridor.asset_ids]
        eo_signals[corridor.id] = max(signals) if signals else 0.0

    uc2_result = uc2.score(uc2_entries)

    def uc3_result_for(scenario_ids):
        """Score every port against the hazard picture active_scenario_ids
        implies. Cheap (array boolean ops on tiles already classified above,
        no model inference), so unlike use case 1's neighbours it is safe to
        recompute once per scenario rather than sharing one result across
        every variant."""
        hazards = active_hazards(registry.hazards, registry.scenarios, scenario_ids)
        entries = []
        for asset_id, (lulc_t0, lulc_t1, observed) in port_lulc_by_asset.items():
            asset = registry.assets[asset_id]
            susceptibility = coastal_susceptibility_score(asset, hazards)
            metrics = port_metrics(
                lulc_t0, lulc_t1,
                coastal_susceptibility=susceptibility,
                access_exposure=ACCESS_EXPOSURE,
                observed_mask=observed,
            )
            entries.append(uc3.score_port(asset, metrics, registry.economics))
        return uc3.score(entries)

    def scene_set_for(scenario_ids):
        return build_scenes.build_scene_set(
            registry, uc1.score(registry, eo_signals, scenario_ids),
            uc2_result, uc3_result_for(scenario_ids), tiles_by_site,
            legend_by_site=legend_by_site, dates_by_site=dates_by_site,
            coverage_by_site=coverage_by_site)

    # Every scenario ships in the payload so the wall can switch between them
    # instantly. Use cases 1 and 3 both read the hazard layer and are rescored
    # per scenario; use case 2 has no hazard dependency and is shared, exactly
    # like the expensive TerraMind pass above.
    baseline = scene_set_for(())
    variants = [(scenario, scene_set_for([scenario.id]))
                for scenario in registry.scenarios.values()]
    print(f"[build] {len(variants)} scenario variant(s) included")

    payload = build_scenes.build(
        registry, baseline, built_at, variants=variants,
        imagery_source="synthetic" if synthetic else "real")
    build_scenes.validate(payload)

    os.makedirs(out_dir, exist_ok=True)
    wall_json = os.path.join(out_dir, "wall.json")
    with open(wall_json, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
        fh.write("\n")

    print(f"[build] wrote {wall_json}")
    print(f"[build] headline {payload['headline']['total_var_label']}")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the DSI command center wall artifact")
    parser.add_argument("--registry-dir", default=DEFAULT_REGISTRY_DIR)
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--built-at", required=True,
                        help="ISO 8601 build timestamp, e.g. 2026-07-27T06:00:00+07:00")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use deterministic synthetic rasters; no network or model")
    parser.add_argument("--model-size", default="base",
                        choices=["tiny", "small", "base", "large"])
    parser.add_argument("--timesteps", type=int, default=10)
    parser.add_argument("--no-fetch", action="store_true",
                        help="Use only imagery already on disk; download nothing. "
                             "Sites without cached imagery render as unavailable.")
    args = parser.parse_args(argv)
    run(args.registry_dir, args.data_dir, args.out_dir, args.built_at,
        synthetic=args.synthetic, model_size=args.model_size,
        timesteps=args.timesteps, no_fetch=args.no_fetch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
