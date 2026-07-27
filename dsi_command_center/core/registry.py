"""Load, validate, and hash the checked-in registry.

Validation is deliberately strict and fails loudly: a registry that names a
non-existent asset or a commodity with no price would otherwise produce a
plausible-looking wall full of silently wrong numbers.
"""
import hashlib
import json
import os

import yaml

from dsi_command_center.core.models import (
    ASSET_TYPES, BANDS, COMMODITIES, HAZARD_TYPES, SEGMENT_MODES,
    Asset, Corridor, HazardBand, Registry, Scenario, Segment,
)

ASSETS_FILE = "assets.geojson"
CORRIDORS_FILE = "corridors.geojson"
HAZARDS_FILE = "hazard_susceptibility.geojson"
SCENARIOS_DIR = "scenarios"
ECONOMICS_FILE = "economics.yaml"


class RegistryError(ValueError):
    """Raised when the registry on disk is missing, malformed, or inconsistent."""


def _require(condition, message):
    if not condition:
        raise RegistryError(message)


def _require_float(value, message):
    """Convert `value` to float, raising RegistryError (not ValueError/TypeError) on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        raise RegistryError(message)


def _read_json(path):
    if not os.path.exists(path):
        raise RegistryError(f"registry file not found: {path}")
    with open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def _registry_files(registry_dir):
    """Every file whose bytes contribute to the registry hash, in stable order."""
    paths = [
        os.path.join(registry_dir, ASSETS_FILE),
        os.path.join(registry_dir, CORRIDORS_FILE),
        os.path.join(registry_dir, HAZARDS_FILE),
        os.path.join(registry_dir, ECONOMICS_FILE),
    ]
    scenarios_dir = os.path.join(registry_dir, SCENARIOS_DIR)
    if os.path.isdir(scenarios_dir):
        paths.extend(
            os.path.join(scenarios_dir, name)
            for name in sorted(os.listdir(scenarios_dir))
            if name.endswith(".json")
        )
    return paths


def _hash_registry(registry_dir):
    digest = hashlib.sha256()
    for path in _registry_files(registry_dir):
        if os.path.exists(path):
            with open(path, "rb") as fh:
                digest.update(fh.read())
    return digest.hexdigest()[:12]


def _load_assets(registry_dir):
    collection = _read_json(os.path.join(registry_dir, ASSETS_FILE))
    assets = {}
    for feature in collection.get("features", []):
        props = feature.get("properties", {})
        asset_id = props.get("id")
        _require(asset_id, f"{ASSETS_FILE} has a feature missing an 'id' property")
        _require(asset_id not in assets, f"duplicate asset id {asset_id!r}")
        _require(
            props.get("commodity") in COMMODITIES,
            f"asset {asset_id!r} has commodity {props.get('commodity')!r}, "
            f"expected one of {COMMODITIES}",
        )
        _require(
            props.get("asset_type") in ASSET_TYPES,
            f"asset {asset_id!r} has asset_type {props.get('asset_type')!r}, "
            f"expected one of {ASSET_TYPES}",
        )
        _require(feature.get("geometry"), f"asset {asset_id!r} has no AOI geometry")
        _require("name" in props, f"asset {asset_id!r} is missing required field 'name'")
        _require("lon" in props, f"asset {asset_id!r} is missing required field 'lon'")
        _require("lat" in props, f"asset {asset_id!r} is missing required field 'lat'")
        _require(
            "throughput_tpd" in props,
            f"asset {asset_id!r} is missing required field 'throughput_tpd'",
        )
        lon = _require_float(
            props["lon"], f"asset {asset_id!r} has non-numeric lon {props['lon']!r}"
        )
        lat = _require_float(
            props["lat"], f"asset {asset_id!r} has non-numeric lat {props['lat']!r}"
        )
        throughput_tpd = _require_float(
            props["throughput_tpd"],
            f"asset {asset_id!r} has non-numeric throughput_tpd {props['throughput_tpd']!r}",
        )
        assets[asset_id] = Asset(
            id=asset_id,
            name=props["name"],
            commodity=props["commodity"],
            asset_type=props["asset_type"],
            lon=lon,
            lat=lat,
            throughput_tpd=throughput_tpd,
            source=props.get("source", "unspecified"),
            geometry=feature["geometry"],
        )
    _require(assets, f"{ASSETS_FILE} contains no assets")
    return assets


def _load_corridors(registry_dir, assets):
    collection = _read_json(os.path.join(registry_dir, CORRIDORS_FILE))
    corridors = {}
    for feature in collection.get("features", []):
        props = feature.get("properties", {})
        corridor_id = props.get("id")
        _require(corridor_id, f"{CORRIDORS_FILE} has a feature missing an 'id' property")
        _require(corridor_id not in corridors, f"duplicate corridor id {corridor_id!r}")
        _require(
            props.get("commodity") in COMMODITIES,
            f"corridor {corridor_id!r} has commodity {props.get('commodity')!r}, "
            f"expected one of {COMMODITIES}",
        )

        asset_ids = props.get("asset_ids") or []
        _require(asset_ids, f"corridor {corridor_id!r} references no assets")
        for asset_id in asset_ids:
            _require(
                asset_id in assets,
                f"corridor {corridor_id!r} references unknown asset {asset_id!r}",
            )

        raw_segments = props.get("segments") or []
        _require(raw_segments, f"corridor {corridor_id!r} has no segments")
        segments = []
        for index, raw in enumerate(raw_segments):
            _require(
                raw.get("mode") in SEGMENT_MODES,
                f"corridor {corridor_id!r} segment {index} has mode {raw.get('mode')!r}, "
                f"expected one of {SEGMENT_MODES}",
            )
            _require(
                len(raw.get("coordinates") or []) >= 2,
                f"corridor {corridor_id!r} segment {index} needs at least two coordinates",
            )
            _require(
                "throughput_tpd" in raw,
                f"corridor {corridor_id!r} segment {index} is missing required field "
                "'throughput_tpd'",
            )
            segment_throughput = _require_float(
                raw["throughput_tpd"],
                f"corridor {corridor_id!r} segment {index} has non-numeric throughput_tpd "
                f"{raw['throughput_tpd']!r}",
            )
            segments.append(Segment(
                mode=raw["mode"],
                throughput_tpd=segment_throughput,
                coordinates=raw["coordinates"],
            ))

        _require("name" in props, f"corridor {corridor_id!r} is missing required field 'name'")
        corridors[corridor_id] = Corridor(
            id=corridor_id,
            name=props["name"],
            commodity=props["commodity"],
            asset_ids=list(asset_ids),
            segments=segments,
        )
    _require(corridors, f"{CORRIDORS_FILE} contains no corridors")
    return corridors


def _load_hazards(registry_dir):
    collection = _read_json(os.path.join(registry_dir, HAZARDS_FILE))
    hazards = []
    for index, feature in enumerate(collection.get("features", [])):
        props = feature.get("properties", {})
        _require(
            props.get("hazard_type") in HAZARD_TYPES,
            f"{HAZARDS_FILE} feature {index} has hazard_type {props.get('hazard_type')!r}, "
            f"expected one of {HAZARD_TYPES}",
        )
        _require(
            props.get("band") in BANDS,
            f"{HAZARDS_FILE} feature {index} has band {props.get('band')!r}, "
            f"expected one of {BANDS}",
        )
        _require(
            feature.get("geometry"),
            f"{HAZARDS_FILE} feature {index} has no geometry",
        )
        hazards.append(HazardBand(
            hazard_type=props["hazard_type"],
            band=props["band"],
            geometry=feature["geometry"],
        ))
    return hazards


def _load_scenarios(registry_dir):
    scenarios_dir = os.path.join(registry_dir, SCENARIOS_DIR)
    scenarios = {}
    if not os.path.isdir(scenarios_dir):
        return scenarios
    for name in sorted(os.listdir(scenarios_dir)):
        if not name.endswith(".json"):
            continue
        raw = _read_json(os.path.join(scenarios_dir, name))
        scenario_id = raw.get("id")
        _require(scenario_id, f"scenario {name} is missing an 'id'")
        _require(
            scenario_id not in scenarios,
            f"duplicate scenario id {scenario_id!r}: already defined before {name}",
        )
        _require(
            raw.get("hazard_type") in HAZARD_TYPES,
            f"scenario {scenario_id!r} has hazard_type {raw.get('hazard_type')!r}, "
            f"expected one of {HAZARD_TYPES}",
        )
        _require(
            raw.get("band") in BANDS,
            f"scenario {scenario_id!r} has band {raw.get('band')!r}, expected one of {BANDS}",
        )
        _require(
            "name" in raw,
            f"scenario {scenario_id!r} in {name} is missing required field 'name'",
        )
        _require(
            "geometry" in raw,
            f"scenario {scenario_id!r} in {name} is missing required field 'geometry'",
        )
        scenarios[scenario_id] = Scenario(
            id=scenario_id,
            name=raw["name"],
            hazard_type=raw["hazard_type"],
            band=raw["band"],
            window=raw.get("window", ""),
            geometry=raw["geometry"],
        )
    return scenarios


def _load_economics(registry_dir, assets, hazards, scenarios):
    path = os.path.join(registry_dir, ECONOMICS_FILE)
    if not os.path.exists(path):
        raise RegistryError(f"registry file not found: {path}")
    with open(path, "rb") as fh:
        raw_text = fh.read().decode("utf-8")
    economics = yaml.safe_load(raw_text) or {}

    for key in ("price_usd_per_tonne", "disruption_days", "protection_uplift",
                "events_per_year", "uncertainty_band", "corridor_weights",
                "eo_gain", "uc2_weights", "uc3_weights",
                "change_disruption_days", "bottleneck_disruption_days"):
        _require(key in economics, f"economics.yaml is missing required key {key!r}")

    for key in ("change_disruption_days", "bottleneck_disruption_days"):
        for status in ("clear", "medium", "high"):
            _require(
                status in economics[key],
                f"economics.yaml {key} is missing status {status!r}",
            )

    prices = economics["price_usd_per_tonne"]
    for commodity in sorted({asset.commodity for asset in assets.values()}):
        _require(
            commodity in prices,
            f"economics.yaml has no price for commodity {commodity!r}, "
            "which is present in assets.geojson",
        )

    disruption = economics["disruption_days"]
    present_hazards = {hazard.hazard_type for hazard in hazards}
    present_hazards.update(scenario.hazard_type for scenario in scenarios.values())
    for hazard_type in sorted(present_hazards):
        _require(
            hazard_type in disruption,
            f"economics.yaml has no disruption_days for hazard {hazard_type!r}",
        )
        for band in BANDS:
            _require(
                band in disruption[hazard_type],
                f"economics.yaml disruption_days.{hazard_type} is missing band {band!r}",
            )
    return economics, raw_text


def load_registry(registry_dir):
    """Load and fully validate the registry at `registry_dir`.

    Raises RegistryError with a message naming the offending file and entity
    if anything is missing, malformed, or internally inconsistent.
    """
    assets = _load_assets(registry_dir)
    corridors = _load_corridors(registry_dir, assets)
    hazards = _load_hazards(registry_dir)
    scenarios = _load_scenarios(registry_dir)
    economics, economics_text = _load_economics(registry_dir, assets, hazards, scenarios)
    return Registry(
        assets=assets,
        corridors=corridors,
        hazards=hazards,
        scenarios=scenarios,
        economics=economics,
        hash=_hash_registry(registry_dir),
        economics_text=economics_text,
    )
