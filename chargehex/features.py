"""Feature engineering: one function per feature group.

Anything that changes over time takes a cutoff date and drops later records first. That single
rule is what keeps future information out of the features (see tests/test_leakage.py).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from chargehex import network
from chargehex.config import HORIZON_MONTHS, POI_TAGS, TARGET
from chargehex.grid import NeighbourIndex

CITY_POPULATION = 10_000  # residents per hexagon (about 2,000 per km²) to count as a city centre


def before(records: pd.DataFrame, cutoff: dt.date) -> pd.DataFrame:
    """Records dated strictly before the cutoff."""
    return records[records["date"] < pd.Timestamp(cutoff)]


def make_target(chargers: pd.DataFrame, cutoff: dt.date, cells: list[str]) -> pd.Series:
    """1 if a device starts operating in the hexagon within 12 months of the cutoff, else 0."""
    start = pd.Timestamp(cutoff)
    end = start + pd.DateOffset(months=HORIZON_MONTHS)
    in_window = chargers["date"].ge(start) & chargers["date"].lt(end)
    positive = set(chargers.loc[in_window, "h3"])
    return pd.Series([int(cell in positive) for cell in cells], index=cells, name=TARGET)


def charging_history(
    chargers: pd.DataFrame, cutoff: dt.date, neighbours: NeighbourIndex
) -> pd.DataFrame:
    """What was already installed in and around each hexagon at the cutoff."""
    cells = neighbours.cells
    past = before(chargers, cutoff)
    last_year = past[past["date"] >= pd.Timestamp(cutoff) - pd.DateOffset(years=1)]

    def count(records: pd.DataFrame) -> pd.Series:
        return records.groupby("h3").size().reindex(cells, fill_value=0)

    grouped = past.groupby("h3")
    age_days = pd.Timestamp(cutoff) - grouped["date"].max()
    out = pd.DataFrame(index=cells)
    out["devices"] = count(past)
    out["fast_devices"] = count(past[past["is_fast"]])
    out["devices_added_1y"] = count(last_year)
    out["fast_devices_added_1y"] = count(last_year[last_year["is_fast"]])
    out["charge_points"] = grouped["points"].sum().reindex(cells, fill_value=0)
    out["operators"] = grouped["operator"].nunique().reindex(cells, fill_value=0)
    out["months_since_last"] = (age_days.dt.days / 30.44).reindex(cells)  # missing: no device yet
    for k in (1, 3):
        out[f"devices_ring{k}"] = neighbours.ring_sum(out["devices"], k)
        out[f"devices_added_1y_ring{k}"] = neighbours.ring_sum(out["devices_added_1y"], k)
    return out


def population(residents: pd.Series, neighbours: NeighbourIndex) -> pd.DataFrame:
    """Residents in the hexagon and in the surrounding rings."""
    out = pd.DataFrame({"population": residents.reindex(neighbours.cells, fill_value=0.0)})
    for k in (1, 3):
        out[f"population_ring{k}"] = neighbours.ring_sum(out["population"], k)
    return out


def points_of_interest(
    pois: pd.DataFrame, cutoff: dt.date, neighbours: NeighbourIndex
) -> pd.DataFrame:
    """OpenStreetMap features as they were mapped on the cutoff date."""
    snapshot = pois[pois["snapshot"] == pd.Timestamp(cutoff)]
    if snapshot.empty:
        raise ValueError(f"No OpenStreetMap snapshot for {cutoff}")
    counts = snapshot.groupby(["h3", "kind"]).size().unstack(fill_value=0)
    out = counts.reindex(index=neighbours.cells, columns=list(POI_TAGS), fill_value=0)
    for kind in ("supermarkets", "fuel_stations"):
        out[f"{kind}_ring1"] = neighbours.ring_sum(out[kind], 1)
    return out


def network_access(
    hex_network: network.HexNetwork, history: pd.DataFrame, poi: pd.DataFrame, pop: pd.DataFrame
) -> pd.DataFrame:
    """Approximate driving minutes to the nearest junction, fast charger and city centre."""
    out = hex_network.road_km.copy()
    sources = {
        "cost_to_junction_min": poi["motorway_junctions"] > 0,
        "cost_to_fast_charger_min": history["fast_devices"] > 0,  # already limited to the past
        "cost_to_city_min": pop["population"] >= CITY_POPULATION,
    }
    for name, is_source in sources.items():
        out[name] = hex_network.minutes_to_nearest(np.flatnonzero(is_source.to_numpy()))
    return out
