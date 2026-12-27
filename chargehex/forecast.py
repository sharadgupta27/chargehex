"""The live forecast: model and newest features, loaded once and kept in memory."""

from __future__ import annotations

import datetime as dt
import pickle
from functools import lru_cache
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from chargehex.blend import blend
from chargehex.config import HORIZON_MONTHS, SHOP_KINDS
from chargehex.grid import to_cell

MAP_RESOLUTIONS = (4, 5, 6, 7)
MAX_MAP_CELLS = 4000
MAX_CACHED_VIEWS = 8  # a large view takes about 5 MB, and the container has 512 MB in total
KM_PER_DEGREE = 111.2  # of latitude

# How the most influential features are described to people.
LABELS = {
    "devices": "Charging devices here",
    "fast_devices": "Fast chargers here",
    "devices_added_1y": "Devices added here last year",
    "fast_devices_added_1y": "Fast chargers added here last year",
    "charge_points": "Charge points here",
    "operators": "Charging companies active here",
    "months_since_last": "Months since the last new device",
    "devices_ring1": "Devices in adjacent hexagons",
    "devices_added_1y_ring1": "Devices added in adjacent hexagons last year",
    "devices_ring3": "Devices in the wider area",
    "devices_added_1y_ring3": "Devices added in the wider area last year",
    "population": "Residents here",
    "population_ring1": "Residents in adjacent hexagons",
    "population_ring3": "Residents in the wider area",
    "rent_eur_m2": "Average rent (EUR/m²)",
    "ownership_pct": "Home ownership (%)",
    "apartment_share": "Share of dwellings in apartment buildings",
    "mean_age": "Average age",
    "supermarkets": "Supermarkets here",
    "fuel_stations": "Fuel stations here",
    "motorway_junctions": "Motorway junction nodes here",
    "motorway_services": "Motorway service areas here",
    "hotels": "Hotels here",
    "car_dealers": "Car dealers here",
    "diy_stores": "DIY stores here",
    "supermarkets_ring1": "Supermarkets in adjacent hexagons",
    "fuel_stations_ring1": "Fuel stations in adjacent hexagons",
    "built_share": "Built-up share of the land",
    "tree_share": "Tree cover share",
    "crop_share": "Cropland share",
    "built_share_ring1": "Built-up share of adjacent hexagons",
    "motorway_km": "Motorway length here (km)",
    "trunk_km": "Trunk road length here (km)",
    "cost_to_junction_min": "Approx. minutes to a motorway junction",
    "cost_to_fast_charger_min": "Approx. minutes to a fast charger",
    "cost_to_city_min": "Approx. minutes to a dense urban area",
    "supermarkets_unserved": "Supermarkets here without a charger",
    "fuel_stations_unserved": "Fuel stations here without a charger",
    "hotels_unserved": "Hotels here without a charger",
    "car_dealers_unserved": "Car dealers here without a charger",
    "diy_stores_unserved": "DIY stores here without a charger",
    "chain_rollout": "Sites expected to be equipped at their chains' pace",
    "chain_rate_max": "Fastest chain rollout among sites without a charger",
    "chain_share_max": "Highest equipped share of a chain with a site still to go",
    "operator_growth_max": "Growth of the fastest growing charging company here (log)",
    "operator_growth_mean": "Average growth of the charging companies here (log)",
    "operator_size_max": "Size of the largest charging company here (log)",
    "shops": "Other shops here",
    "shop_kinds": "Different kinds of shops here",
    "shops_ring1": "Other shops in adjacent hexagons",
    "shops_ring3": "Other shops in the wider area",
    "shops_unserved": "Other shops here without a charger",
    "shop_rollout": "Other shops expected to be equipped at their chains' pace",
    "shop_rate_max": "Fastest chain rollout among other shops without a charger",
    "shop_share_max": "Highest equipped share of a shop chain with a branch still to go",
}
# OpenStreetMap's words for the kinds of shops, where they need an explanation.
_KIND_NAMES = {
    "drugstores": "drugstores",
    "other_shops": "rare kinds",
    "trade": "builders' merchants",
    "vacant": "vacant premises",
    "yes": "unspecified kind",
}
for _kind in SHOP_KINDS:
    _name = _KIND_NAMES.get(_kind, _kind.replace("_", " "))
    LABELS[f"shop_{_kind}"] = f"Shops here: {_name}"
    LABELS[f"shop_{_kind}_unserved"] = f"Shops here without a charger: {_name}"


class OutsideGridError(LookupError):
    """The location is not covered by the forecast."""


class Forecast:
    """Scores every hexagon at start-up, so that requests are simple lookups."""

    def __init__(self, model_path: Path, features_path: Path):
        # Only open files you trust: a pickle can run code, and LightGBM does not check the trees
        # it reads (CVE-2026-92786).
        with model_path.open("rb") as file:
            bundle = pickle.load(file)
        self.model = bundle["model"]
        self.features: list[str] = bundle["features"]
        self.threshold: float = bundle["threshold"]
        self.metrics: dict = bundle["metrics"]
        self.created_at: str = bundle["created_at"]

        table = pd.read_parquet(features_path).set_index("h3")
        cutoff = table.pop("cutoff").iloc[0]
        self.window_start: dt.date = cutoff.date()
        end = cutoff + pd.DateOffset(months=HORIZON_MONTHS) - pd.Timedelta(days=1)
        self.window_end: dt.date = end.date()

        network: pd.Series = bundle["network_probability"]
        if bundle["network_cutoff"] != cutoff or not network.index.equals(table.index):
            raise ValueError("model.bin does not belong to this feature table: run train.py again")
        trees = self.model.predict_proba(table[self.features], num_threads=1)[:, 1]
        table["probability"] = blend(trees, network)
        table["rank"] = table["probability"].rank(ascending=False, method="first").astype(int)
        self.table = table
        self._levels = {resolution: self._aggregate(resolution) for resolution in MAP_RESOLUTIONS}

    def _aggregate(self, resolution: int) -> pd.DataFrame:
        """Average the forecast over larger hexagons, for zoomed-out maps."""
        parents = [h3.cell_to_parent(cell, resolution) for cell in self.table.index]
        grouped = self.table.groupby(np.array(parents))
        level = grouped.agg(
            probability=("probability", "mean"),
            devices=("devices", "sum"),
            population=("population", "sum"),
        )
        level[["lat", "lon"]] = [h3.cell_to_latlng(cell) for cell in level.index]
        return level

    def explain(self, cell: str, top: int = 5) -> list[dict]:
        """Features that moved the LightGBM half of the forecast most (SHAP values, log-odds)."""
        row = self.table.loc[[cell], self.features]
        effects = self.model.predict_proba(row, pred_contrib=True, num_threads=1)[0][:-1]
        factors = []
        for i in np.argsort(-np.abs(effects))[:top]:
            name = self.features[i]
            value = float(row.iloc[0, i])
            factors.append(
                {
                    "feature": name,
                    "label": LABELS[name],
                    "value": None if np.isnan(value) else round(value, 2),
                    "effect": round(float(effects[i]), 3),
                }
            )
        return factors

    def predict(self, lat: float, lon: float) -> dict:
        """Forecast for the hexagon that contains a coordinate."""
        cell = to_cell(lat, lon)
        if cell not in self.table.index:
            raise OutsideGridError(f"({lat}, {lon}) is outside Germany's hexagon grid")
        row = self.table.loc[cell]
        return {
            "h3_index": cell,
            "state": row["state"],
            "probability": round(float(row["probability"]), 4),
            "new_charger_expected": bool(row["probability"] >= self.threshold),
            "threshold": round(self.threshold, 4),
            "rank": int(row["rank"]),
            "hexagons": len(self.table),
            "existing_devices": int(row["devices"]),
            "existing_fast_devices": int(row["fast_devices"]),
            "population": round(float(row["population"])),
            "forecast_start": self.window_start,
            "forecast_end": self.window_end,
            "top_factors": self.explain(cell),
            "boundary": h3.cell_to_boundary(cell),
        }

    @lru_cache(maxsize=MAX_CACHED_VIEWS)  # noqa: B019 - one instance lives as long as the process
    def hexagons(self, west: float, south: float, east: float, north: float, zoom: int) -> dict:
        """GeoJSON of the hexagons in view, as detailed as the zoom level and size limit allow."""
        wanted = 7 if zoom >= 11 else 6 if zoom >= 9 else 5 if zoom >= 6 else 4
        for resolution in range(wanted, MAP_RESOLUTIONS[0] - 1, -1):
            level = self._levels[resolution]
            # Centres just outside the view belong to hexagons that still reach into it.
            reach = 1.3 * h3.average_hexagon_edge_length(resolution, unit="km") / KM_PER_DEGREE
            reach_lon = reach / np.cos(np.radians(55))  # Germany's north, where degrees are short
            view = level[
                level["lat"].between(south - reach, north + reach)
                & level["lon"].between(west - reach_lon, east + reach_lon)
            ]
            if len(view) <= MAX_MAP_CELLS:
                break
        features = []
        for cell, row in zip(view.index, view.itertuples(index=False), strict=True):
            ring = [[round(lon, 5), round(lat, 5)] for lat, lon in h3.cell_to_boundary(cell)]
            features.append(
                {
                    "type": "Feature",
                    "id": cell,
                    "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
                    "properties": {
                        "probability": round(float(row.probability), 4),
                        "devices": int(row.devices),
                        "population": round(float(row.population)),
                    },
                }
            )
        return {"type": "FeatureCollection", "resolution": resolution, "features": features}
