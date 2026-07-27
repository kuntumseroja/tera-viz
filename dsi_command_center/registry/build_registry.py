"""Generate the demo registry GeoJSON from compact tables.

Run with:
    venv/bin/python -m dsi_command_center.registry.build_registry

Coordinates are public, approximate reference points for well-known
Indonesian coal, palm-oil, and nickel/ferro-alloy operations and their export
terminals. They stand in for DSI's asset master and are accurate to roughly a
few kilometres. See PROVENANCE.md.
"""
import json
import os

AOI_HALF_DEG = 0.011  # ~2.4 km box, matched to a 224 px Sentinel-2 tile at 10 m

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# id, name, commodity, asset_type, lon, lat, throughput_tpd
ASSETS = [
    ("kideco_paser", "Kideco - Paser", "coal", "mine", 116.1500, -1.6333, 90000),
    ("adaro_tabalong", "Adaro - Tabalong", "coal", "mine", 115.4667, -2.1833, 160000),
    ("berau_coal", "Berau Coal - Berau", "coal", "mine", 117.3500, 2.0500, 70000),
    ("bukit_asam", "Bukit Asam - Muara Enim", "coal", "mine", 103.7800, -3.7500, 80000),
    ("rokan_hulu", "Rokan Hulu Estate", "cpo", "plantation", 100.7833, 0.9833, 2400),
    ("pelalawan", "Pelalawan Estate and Mill", "cpo", "mill", 102.0000, -0.1500, 3100),
    ("kotawaringin", "Kotawaringin Estate", "cpo", "plantation", 111.6667, -2.6500, 2800),
    ("imip_morowali", "IMIP Morowali", "ferro_alloy", "smelter", 121.9500, -2.6200, 11000),
    ("konawe_smelter", "Konawe Smelter", "ferro_alloy", "smelter", 122.1500, -3.9500, 6000),
    ("tarahan_terminal", "Tarahan Coal Terminal", "coal", "port", 105.3167, -5.5333, 70000),
    ("taboneo_anchorage", "Taboneo Anchorage", "coal", "port", 114.4500, -3.7000, 150000),
    ("dumai_terminal", "Dumai Terminal", "cpo", "port", 101.4500, 1.6800, 5200),
]

# id, name, commodity, [asset_ids], [(mode, throughput_tpd, [(lon, lat), ...]), ...]
CORRIDORS = [
    ("barito_barge", "Barito Barge Corridor", "coal",
     ["adaro_tabalong", "taboneo_anchorage"],
     [("road", 160000, [(115.4667, -2.1833), (115.3800, -2.3500)]),
      ("barge", 150000, [(115.3800, -2.3500), (114.7500, -3.2000), (114.4500, -3.7000)])]),

    ("paser_haul_road", "Paser Haul Road Corridor", "coal",
     ["kideco_paser"],
     [("road", 90000, [(116.1500, -1.6333), (116.3500, -1.7500)]),
      ("sea", 90000, [(116.3500, -1.7500), (116.6000, -1.8500)])]),

    ("berau_river", "Berau River Corridor", "coal",
     ["berau_coal"],
     [("road", 70000, [(117.3500, 2.0500), (117.5000, 2.1000)]),
      ("barge", 70000, [(117.5000, 2.1000), (117.8500, 2.2500)])]),

    ("tanjung_enim_rail", "Tanjung Enim Rail Corridor", "coal",
     ["bukit_asam", "tarahan_terminal"],
     [("rail", 80000, [(103.7800, -3.7500), (104.5000, -4.5000), (105.3167, -5.5333)])]),

    ("riau_cpo", "Riau CPO Corridor", "cpo",
     ["rokan_hulu", "pelalawan", "dumai_terminal"],
     [("road", 2400, [(100.7833, 0.9833), (101.1000, 1.2000)]),
      ("road", 3100, [(102.0000, -0.1500), (101.6000, 0.7000), (101.1000, 1.2000)]),
      ("road", 5200, [(101.1000, 1.2000), (101.4500, 1.6800)])]),

    ("sulawesi_ferro", "Sulawesi Ferro Alloy Corridor", "ferro_alloy",
     ["imip_morowali", "konawe_smelter"],
     [("road", 6000, [(122.1500, -3.9500), (121.9500, -2.6200)]),
      ("sea", 11000, [(121.9500, -2.6200), (122.4000, -2.2000)])]),
]

# hazard_type, band, (min_lon, min_lat, max_lon, max_lat)
#
# Baseline bands are capped at "medium" everywhere on purpose: a corridor
# already pinned at "high" before any scenario fires leaves the interactive
# scenarios (barito_flood, riau_haze, sulawesi_seismic) nothing to escalate,
# and a corridor pinned at maximum hazard year-round is not a credible
# baseline in its own right. "High" now only appears once a scenario is
# layered on top of this table.
HAZARDS = [
    ("flood", "medium", (114.20, -3.90, 115.60, -2.00)),    # Barito basin
    ("flood", "medium", (103.50, -5.80, 105.60, -3.50)),    # South Sumatra lowlands
    ("flood", "medium", (101.00, 1.30, 101.80, 1.95)),      # Dumai coastal plain
    ("landslide", "medium", (116.00, -1.90, 116.70, -1.45)),# Paser uplands
    ("landslide", "medium", (117.20, 1.90, 117.95, 2.35)),  # Berau uplands
    ("wildfire", "medium", (100.50, -0.40, 102.30, 1.20)),  # Riau peat
    ("wildfire", "medium", (111.40, -2.90, 112.00, -2.35)), # Central Kalimantan peat
    ("volcanic", "medium", (105.10, -5.80, 105.60, -5.30)), # Sunda Strait
    ("seismic", "medium", (121.60, -4.20, 122.60, -2.10)),  # Sulawesi fault zone
    ("seismic", "medium", (100.40, -0.60, 102.40, 1.30)),   # Sumatra fault
]


def _box(lon, lat, half=AOI_HALF_DEG):
    """Closed square ring centred on (lon, lat)."""
    return [[
        [round(lon - half, 6), round(lat - half, 6)],
        [round(lon + half, 6), round(lat - half, 6)],
        [round(lon + half, 6), round(lat + half, 6)],
        [round(lon - half, 6), round(lat + half, 6)],
        [round(lon - half, 6), round(lat - half, 6)],
    ]]


def _bbox_ring(min_lon, min_lat, max_lon, max_lat):
    return [[
        [min_lon, min_lat], [max_lon, min_lat],
        [max_lon, max_lat], [min_lon, max_lat], [min_lon, min_lat],
    ]]


def build_assets():
    features = []
    for asset_id, name, commodity, asset_type, lon, lat, tpd in ASSETS:
        features.append({
            "type": "Feature",
            "properties": {
                "id": asset_id, "name": name, "commodity": commodity,
                "asset_type": asset_type, "lon": lon, "lat": lat,
                "throughput_tpd": float(tpd),
                "source": "public reference point, approximate to a few km",
            },
            "geometry": {"type": "Polygon", "coordinates": _box(lon, lat)},
        })
    return {"type": "FeatureCollection", "features": features}


def build_corridors():
    features = []
    for corridor_id, name, commodity, asset_ids, segments in CORRIDORS:
        features.append({
            "type": "Feature",
            "properties": {
                "id": corridor_id, "name": name, "commodity": commodity,
                "asset_ids": asset_ids,
                "segments": [
                    {"mode": mode, "throughput_tpd": float(tpd),
                     "coordinates": [[lon, lat] for lon, lat in coords]}
                    for mode, tpd, coords in segments
                ],
            },
            "geometry": {
                "type": "MultiLineString",
                "coordinates": [[[lon, lat] for lon, lat in coords]
                                for _, _, coords in segments],
            },
        })
    return {"type": "FeatureCollection", "features": features}


def build_hazards():
    features = []
    for hazard_type, band, bbox in HAZARDS:
        features.append({
            "type": "Feature",
            "properties": {"hazard_type": hazard_type, "band": band},
            "geometry": {"type": "Polygon", "coordinates": _bbox_ring(*bbox)},
        })
    return {"type": "FeatureCollection", "features": features}


def _write(name, payload):
    path = os.path.join(OUT_DIR, name)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1)
        fh.write("\n")
    print(f"wrote {path}")


def main():
    _write("assets.geojson", build_assets())
    _write("corridors.geojson", build_corridors())
    _write("hazard_susceptibility.geojson", build_hazards())


if __name__ == "__main__":
    main()
