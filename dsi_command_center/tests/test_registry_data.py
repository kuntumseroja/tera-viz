"""Guards on the checked-in demo registry itself, not on the loader."""
import os

from dsi_command_center.core.models import COMMODITIES
from dsi_command_center.core.registry import load_registry

REGISTRY_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "registry")

EXPECTED_ASSETS = {
    "kideco_paser", "adaro_tabalong", "berau_coal", "bukit_asam",
    "rokan_hulu", "pelalawan", "kotawaringin",
    "imip_morowali", "konawe_smelter",
    "tarahan_terminal", "taboneo_anchorage", "dumai_terminal",
}
EXPECTED_CORRIDORS = {
    "barito_barge", "paser_haul_road", "berau_river",
    "tanjung_enim_rail", "riau_cpo", "sulawesi_ferro",
}


def test_registry_loads_and_has_expected_shape():
    registry = load_registry(REGISTRY_DIR)
    assert set(registry.assets) == EXPECTED_ASSETS
    assert set(registry.corridors) == EXPECTED_CORRIDORS


def test_all_three_commodities_are_represented():
    registry = load_registry(REGISTRY_DIR)
    present = {asset.commodity for asset in registry.assets.values()}
    assert present == set(COMMODITIES)


def test_every_commodity_has_at_least_one_corridor():
    registry = load_registry(REGISTRY_DIR)
    covered = {corridor.commodity for corridor in registry.corridors.values()}
    assert covered == set(COMMODITIES)


def test_three_ports_exist_and_span_coal_and_cpo():
    registry = load_registry(REGISTRY_DIR)
    ports = [a for a in registry.assets.values() if a.asset_type == "port"]
    assert len(ports) == 3
    assert {p.commodity for p in ports} == {"coal", "cpo"}


def test_all_assets_sit_inside_indonesia_bbox():
    registry = load_registry(REGISTRY_DIR)
    for asset in registry.assets.values():
        assert 95.0 <= asset.lon <= 141.0, f"{asset.id} lon out of range"
        assert -11.0 <= asset.lat <= 6.0, f"{asset.id} lat out of range"


def test_every_asset_aoi_is_a_closed_polygon_around_its_centroid():
    registry = load_registry(REGISTRY_DIR)
    for asset in registry.assets.values():
        ring = asset.geometry["coordinates"][0]
        assert asset.geometry["type"] == "Polygon"
        assert ring[0] == ring[-1], f"{asset.id} AOI ring is not closed"
        lons = [pt[0] for pt in ring]
        lats = [pt[1] for pt in ring]
        assert min(lons) < asset.lon < max(lons), f"{asset.id} centroid outside AOI"
        assert min(lats) < asset.lat < max(lats), f"{asset.id} centroid outside AOI"


def test_hazard_layer_covers_all_five_types():
    registry = load_registry(REGISTRY_DIR)
    assert {h.hazard_type for h in registry.hazards} == {
        "flood", "landslide", "wildfire", "volcanic", "seismic"}
