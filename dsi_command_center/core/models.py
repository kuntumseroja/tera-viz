"""Frozen dataclasses for every registry entity.

Geometries stay as raw GeoJSON dicts rather than shapely objects so these
models remain trivially serializable and the core modules stay import-light.
Callers that need geometry operations construct shapely shapes on demand.
"""
from dataclasses import dataclass
from typing import Any, Dict, List

COMMODITIES = ("coal", "cpo", "ferro_alloy")
ASSET_TYPES = ("mine", "plantation", "mill", "smelter", "port")
HAZARD_TYPES = ("flood", "landslide", "wildfire", "volcanic", "seismic")
SEGMENT_MODES = ("road", "rail", "barge", "sea")
BANDS = ("low", "medium", "high")


@dataclass(frozen=True)
class Asset:
    id: str
    name: str
    commodity: str
    asset_type: str
    lon: float
    lat: float
    throughput_tpd: float
    source: str
    geometry: Dict[str, Any]


@dataclass(frozen=True)
class Segment:
    mode: str
    throughput_tpd: float
    coordinates: List[List[float]]


@dataclass(frozen=True)
class Corridor:
    id: str
    name: str
    commodity: str
    asset_ids: List[str]
    segments: List[Segment]

    @property
    def throughput_tpd(self):
        """A corridor moves no more than its thinnest segment."""
        return min(seg.throughput_tpd for seg in self.segments)


@dataclass(frozen=True)
class HazardBand:
    hazard_type: str
    band: str
    geometry: Dict[str, Any]


@dataclass(frozen=True)
class Scenario:
    id: str
    name: str
    hazard_type: str
    band: str
    window: str
    geometry: Dict[str, Any]


@dataclass(frozen=True)
class Registry:
    assets: Dict[str, Asset]
    corridors: Dict[str, Corridor]
    hazards: List[HazardBand]
    scenarios: Dict[str, Scenario]
    economics: Dict[str, Any]
    hash: str = ""
    # The raw text of economics.yaml, comments and all. economics.yaml states
    # that it is "displayed verbatim in the wall's Assumptions panel", so the
    # parsed `economics` dict alone cannot satisfy that -- a dict has no
    # comments left to show. This field is what the wall actually renders.
    economics_text: str = ""
