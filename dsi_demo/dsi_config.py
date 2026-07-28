"""
DSI (export governance) domain configuration — coal mining concessions, CPO
(crude palm oil) estates, coal export ports, and use-case metadata for
TerraMind satellite verification.

All coordinates are public/approximate reference points for known Indonesian
coal and palm-oil regions, used as demo stand-ins. No DSI-internal data.
"""

PIXEL_AREA_HA = 0.01  # one Sentinel-2 10m pixel = 100 m^2 = 0.01 ha

DSI_SITES = {
    "Kideco Coal Concession (Paser)": {
        "lon": 116.1500, "lat": -1.6333,
        "type": "Coal Mining Concession",
        "commodity": "coal",
        "region": "East Kalimantan",
        "description": "Major open-pit thermal coal concession in the Paser coalfield.",
    },
    "Adaro Coal Concession (Tabalong)": {
        "lon": 115.4667, "lat": -2.1833,
        "type": "Coal Mining Concession",
        "commodity": "coal",
        "region": "South Kalimantan",
        "description": "Large-scale open-pit coal mining concession on the Barito river.",
    },
    "Rokan Hulu CPO Estate": {
        "lon": 100.7833, "lat": 0.9833,
        "type": "Oil Palm Estate",
        "commodity": "cpo",
        "region": "Riau",
        "description": "Established oil palm plantation estate adjacent to peat forest.",
    },
    "Kotawaringin CPO Estate": {
        "lon": 111.6667, "lat": -2.6500,
        "type": "Oil Palm Estate",
        "commodity": "cpo",
        "region": "Central Kalimantan",
        "description": "Oil palm estate bordering protected peat-swamp forest, EUDR-sensitive.",
    },
    "Tarahan Coal Export Terminal": {
        "lon": 105.3167, "lat": -5.5333,
        "type": "Coal Export Port",
        "commodity": "coal",
        "region": "Lampung",
        "description": "Major coal stockpile and vessel-loading terminal serving South Sumatra mines.",
    },
}

# Maps each DSI_SITES key to a filesystem/GeoJSON-safe slug. Used consistently
# by data_loader.py, download_dsi_data.py, geo_core/sar_ingest.py, and
# generate_synthetic_dataset.py so file names and GeoJSON "id" properties
# always agree.
DSI_SITE_SLUGS = {
    "Kideco Coal Concession (Paser)": "kideco_paser",
    "Adaro Coal Concession (Tabalong)": "adaro_tabalong",
    "Rokan Hulu CPO Estate": "rokan_hulu",
    "Kotawaringin CPO Estate": "kotawaringin",
    "Tarahan Coal Export Terminal": "tarahan_terminal",
}

DSI_USE_CASES = {
    "export_verification": {
        "name": "Independent Production & Export Verification",
        "description": (
            "Cross-check declared export volumes against satellite-observed "
            "mining/clearing footprint growth to flag under- or over-declaration."
        ),
        "modalities_in": ["S2L2A"],
        "modalities_out": ["LULC"],
        "priority": "HIGH",
        "commodities": ["coal", "cpo"],
    },
    "cpo_traceability": {
        "name": "Deforestation-Free CPO Traceability",
        "description": (
            "Detect forest-to-plantation conversion inside an estate boundary since "
            "an EUDR-style cutoff date, to certify deforestation-free CPO supply."
        ),
        "modalities_in": ["S2L2A"],
        "modalities_out": ["LULC"],
        "priority": "HIGH",
        "commodities": ["cpo"],
    },
    "port_stockpile": {
        "name": "Port, Stockpile & Vessel Monitoring",
        "description": (
            "Track coal stockpile footprint changes at export terminals as a proxy "
            "for loading/shipment activity. NOTE: TerraMind's 10m resolution cannot "
            "resolve individual vessels — this is an area-based proxy, not vessel detection."
        ),
        "modalities_in": ["S2L2A"],
        "modalities_out": ["LULC"],
        "priority": "MEDIUM",
        "commodities": ["coal"],
    },
    "concession_compliance": {
        "name": "Concession Compliance & Illegal-Activity Detection",
        "description": (
            "Detect disturbance outside a licensed concession/estate boundary, using "
            "SAR to see through cloud cover for continuous monitoring."
        ),
        "modalities_in": ["S2L2A"],
        "modalities_out": ["LULC", "S1GRD"],
        "priority": "HIGH",
        "commodities": ["coal", "cpo"],
    },
    "supply_forecast": {
        "name": "National Supply Forecasting",
        "description": (
            "Forecast near-term coal/CPO supply trends from aggregated footprint "
            "and stockpile time series. Illustrative only until fine-tuned on real "
            "DSI production data."
        ),
        "modalities_in": [],
        "modalities_out": [],
        "priority": "LOW",
        "commodities": ["coal", "cpo"],
    },
}

LULC_CLASSES = {
    0: "No Data", 1: "Water", 2: "Trees", 3: "Grass", 4: "Flooded Vegetation",
    5: "Crops", 6: "Scrub/Shrub", 7: "Built Area", 8: "Bare Ground", 9: "Snow/Ice",
}

# ESA WorldCover has no dedicated mining/clearing class, so bare ground, built
# area, and scrub stand in as a "disturbed footprint" proxy for active
# extraction or land clearing.
DISTURBANCE_CLASSES = {6, 7, 8}

FOREST_CLASS = 2  # "Trees" — baseline class for deforestation detection

EUDR_CUTOFF_DATE = "2020-12-31"  # EU Deforestation Regulation reference date
