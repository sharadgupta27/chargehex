"""Paths, dates, data sources and feature lists used by every part of the project."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

CHARGERS_PATH = PROCESSED_DIR / "chargers.parquet"  # trimmed charging register
SITES_PATH = PROCESSED_DIR / "sites.parquet"  # supermarkets, fuel stations, hotels, per snapshot
SHOPS_PATH = PROCESSED_DIR / "shops.parquet"  # every other kind of shop, per snapshot
PANEL_PATH = PROCESSED_DIR / "hex_panel.parquet"  # hexagon x cutoff date, with target
LATEST_PATH = PROCESSED_DIR / "hex_latest.parquet"  # newest features, no target (service input)
MODEL_PATH = ROOT / "model.bin"
NETWORK_PATH = ROOT / "network.pt"  # weights of the neural network

SEED = 42

# --- Grid -------------------------------------------------------------------
RESOLUTION = 7  # H3 resolution, about 5 km² per hexagon
BLOCK_RESOLUTION = 3  # parent cells (about 12,400 km²) kept together in spatial cross-validation

# --- Dates ------------------------------------------------------------------
# Features describe the situation before a cutoff. The target covers the 12 months from it.
TRAIN_CUTOFFS = [dt.date(2022, 11, 1), dt.date(2023, 11, 1)]
VALID_CUTOFF = dt.date(2024, 11, 1)
TEST_CUTOFF = dt.date(2025, 11, 1)
PANEL_CUTOFFS = [*TRAIN_CUTOFFS, VALID_CUTOFF, TEST_CUTOFF]
LATEST_CUTOFF = dt.date(2026, 11, 1)  # features for the live forecast, outcome still unknown
HORIZON_MONTHS = 12

# --- Data sources -----------------------------------------------------------
REGISTER_URL = (
    "https://data.bundesnetzagentur.de/Bundesnetzagentur/DE/Fachthemen/ElektrizitaetundGas/"
    "E-Mobilitaet/Ladesaeulenregister_BNetzA_2026-12-08.csv"
)
CENSUS_BASE_URL = "https://www.destatis.de/static/DE/zensus/gitterdaten"
CENSUS_FILES = {
    "population": "Zensus2022_Bevoelkerungszahl.zip",
    "rent": "Durchschnittliche_Nettokaltmiete_und_Anzahl_der_Wohnungen.zip",
    "ownership": "Eigentuemerquote_in_Gitterzellen.zip",
    "age": "Durchschnittsalter_in_Gitterzellen.zip",
    "dwellings": "Wohnungen_nach_Gebaeudetyp_Groesse.zip",
}
BOUNDARIES_URL = (
    "https://daten.gdz.bkg.bund.de/produkte/vg/vg250_ebenen_0101/aktuell/"
    "vg250_01-01.utm32s.gpkg.ebenen.zip"
)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)
WORLDCOVER_TILES = [f"N{lat}E{lon:03d}" for lat in (45, 48, 51, 54) for lon in (3, 6, 9, 12, 15)]

# Points of interest: feature name -> OpenStreetMap tag. Charging stations are left out on
# purpose, because they are the thing we predict.
POI_TAGS = {
    "supermarkets": ("shop", "supermarket"),
    "fuel_stations": ("amenity", "fuel"),
    "motorway_junctions": ("highway", "motorway_junction"),
    "motorway_services": ("highway", "services"),
    "hotels": ("tourism", "hotel"),
    "car_dealers": ("shop", "car"),
    "diy_stores": ("shop", "doityourself"),
}
# Every other value of OpenStreetMap's "shop" tag with at least 1,000 entries in the grid on the
# first map date. The rarer ones, over 1,000 values, are counted together as "other_shops".
SHOP_KINDS = """
    alcohol antiques art bakery beauty bed beverages bicycle books butcher car_parts
    car_repair clothes coffee computer confectionery convenience copyshop cosmetics deli
    department_store drugstores dry_cleaning electronics fabric farm florist
    funeral_directors furniture garden_centre gift greengrocer hairdresser hardware
    hearing_aids houseware interior_decoration jewelry kiosk kitchen laundry mall massage
    medical_supply mobile_phone motorcycle newsagent optician pet photo seafood second_hand
    shoes sports stationery tailor tattoo ticket tobacco toys trade travel_agency tyres
    vacant variety_store wholesale wine yes other_shops
""".split()  # noqa: SIM905

# --- Features ---------------------------------------------------------------
FEATURE_GROUPS = {
    "charging_history": [
        "devices",
        "fast_devices",
        "devices_added_1y",
        "fast_devices_added_1y",
        "charge_points",
        "operators",
        "months_since_last",
        "devices_ring1",
        "devices_added_1y_ring1",
        "devices_ring3",
        "devices_added_1y_ring3",
    ],
    "population": ["population", "population_ring1", "population_ring3"],
    "socio_economic": ["rent_eur_m2", "ownership_pct", "apartment_share", "mean_age"],
    "points_of_interest": [*POI_TAGS, "supermarkets_ring1", "fuel_stations_ring1"],
    "land_cover": ["built_share", "tree_share", "crop_share", "built_share_ring1"],
    "network_access": [
        "motorway_km",
        "trunk_km",
        "cost_to_junction_min",
        "cost_to_fast_charger_min",
        "cost_to_city_min",
    ],
}
FEATURES = [name for group in FEATURE_GROUPS.values() for name in group]
# Summaries of the individual sites in a hexagon, see chargehex/sites.py.
SITE_FEATURES = [
    "supermarkets_unserved",
    "fuel_stations_unserved",
    "hotels_unserved",
    "car_dealers_unserved",
    "diy_stores_unserved",
    "chain_rollout",
    "chain_rate_max",
    "chain_share_max",
    "operator_growth_max",
    "operator_growth_mean",
    "operator_size_max",
]
# All other shops, see chargehex/sites.py: totals first, then two counts per kind.
SHOP_TOTALS = [
    "shops",
    "shop_kinds",
    "shops_ring1",
    "shops_ring3",
    "shops_unserved",
    "shop_rollout",
    "shop_rate_max",
    "shop_share_max",
]
SHOP_FEATURES = [
    *SHOP_TOTALS,
    *(f"shop_{kind}" for kind in SHOP_KINDS),
    *(f"shop_{kind}_unserved" for kind in SHOP_KINDS),
]
ALL_FEATURES = FEATURES + SITE_FEATURES + SHOP_FEATURES  # inputs of the final LightGBM model
NETWORK_FEATURES = FEATURES + SHOP_TOTALS  # the network also reads the sites one by one
TARGET = "target"
