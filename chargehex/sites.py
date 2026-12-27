"""Individual sites (shops, fuel stations, hotels) and how far their chain's rollout has come.

Counting supermarkets hides what matters most: retail chains equip their branches one after the
other, so a branch without a charger is likely to be next if its chain is building quickly.
Everything here uses only devices that started operating before the cutoff.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from chargehex.config import SHOP_FEATURES, SHOP_KINDS, SITE_FEATURES
from chargehex.features import before
from chargehex.grid import NeighbourIndex

SERVED_KM = 0.15  # a device this close is taken to belong to the site
NEARBY_KM = 0.5
MIN_BRANCHES = 40  # smaller chains are treated like independent sites

# One spelling per chain: OpenStreetMap has "ALDI Nord", "Aldi" and "ALDI Süd", for example.
_CHAIN = re.compile(
    r"\b(aldi|netto|lidl|edeka|rewe|penny|kaufland|norma|nahkauf|marktkauf|globus|famila|hit|tegut"
    r"|combi|aral|shell|esso|total|avia|jet|agip|hem|star|bft|raiffeisen|obi|hagebau|toom|bauhaus"
    r"|hellweg|hornbach|volkswagen|mercedes|bmw|ibis|mercure)"
)
_DRUGSTORE = re.compile(r"(dm\b|rossmann|muller|budni)")

SITE_COLUMNS = [
    "log_km_device",
    "log_km_fast",
    "served",
    "devices_150m",
    "devices_500m",
    "devices_500m_1y",
    "chain_share",
    "chain_rate",
    "chain_size",
]
DEVICE_COLUMNS = ["fast", "power", "points", "age", "new", "operator_size", "operator_growth"]


def plain_name(tags: dict) -> str:
    """Brand, operator or name in lower case, without accents and punctuation."""
    name = tags.get("brand") or tags.get("operator") or tags.get("name") or ""
    plain = unicodedata.normalize("NFKD", name.lower()).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", plain).strip()


def brand_of(tags: dict) -> str:
    """Chain name in a uniform spelling, or an empty string if nothing is known."""
    plain = plain_name(tags)
    match = _CHAIN.search(plain)
    return match.group(1) if match else plain


def shop_brand_of(kind: str, tags: dict) -> str:
    """The same for the shops in SHOP_KINDS, which other chains run."""
    plain = plain_name(tags)
    match = _DRUGSTORE.match(plain) if kind == "drugstores" else None
    return match.group(1) if match else plain


def to_km(table: pd.DataFrame) -> np.ndarray:
    """Approximate flat coordinates in kilometres. Accurate for the short distances used here."""
    lat, lon = table["lat"].to_numpy(float), table["lon"].to_numpy(float)
    return np.column_stack([lat * 111.2, (lon - 10.4) * 111.32 * np.cos(np.radians(lat))])


def _nearest_km(devices: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cKDTree(devices).query(points)[0] if len(devices) else np.full(len(points), 500.0)


def _within(devices: np.ndarray, points: np.ndarray, km: float) -> np.ndarray:
    if not len(devices):
        return np.zeros(len(points))
    return cKDTree(devices).query_ball_point(points, km, return_length=True)


def _last_year(past: pd.DataFrame, cutoff: dt.date) -> pd.Series:
    return past["date"] >= pd.Timestamp(cutoff) - pd.DateOffset(years=1)


def chain_ids(sites: pd.DataFrame) -> pd.Series:
    """Kind and brand for chains with enough branches, only the kind for all other sites."""
    kind, brand = sites["kind"].astype(str), sites["brand"].astype(str)
    chain = kind + "|" + brand
    large = chain.map(chain.value_counts()).ge(MIN_BRANCHES) & brand.ne("")
    return chain.where(large, kind + "|")


def site_context(sites: pd.DataFrame, chargers: pd.DataFrame, cutoff: dt.date) -> pd.DataFrame:
    """One row per site on the map at the cutoff, with its surroundings and chain."""
    now = sites[sites["snapshot"] == pd.Timestamp(cutoff)].reset_index(drop=True)
    if now.empty:
        raise ValueError(f"No OpenStreetMap snapshot for {cutoff}")
    past = before(chargers, cutoff)
    recent = _last_year(past, cutoff).to_numpy()
    points, devices = to_km(now), to_km(past)

    km_device = _nearest_km(devices, points)
    served = km_device < SERVED_KM
    out = pd.DataFrame({"h3": now["h3"], "kind": now["kind"].astype(str), "chain": chain_ids(now)})
    out["log_km_device"] = np.log(km_device + 0.02)
    fast = past["is_fast"].to_numpy(bool)
    out["log_km_fast"] = np.log(_nearest_km(devices[fast], points) + 0.05)
    out["served"] = served.astype(float)
    out["devices_150m"] = np.log1p(_within(devices, points, SERVED_KM))
    out["devices_500m"] = np.log1p(_within(devices, points, NEARBY_KM))
    out["devices_500m_1y"] = np.log1p(_within(devices[recent], points, NEARBY_KM))

    # Share of the chain's branches with a charger, and how many of the others got one last year.
    served_before = _nearest_km(devices[~recent], points) < SERVED_KM
    chain = pd.DataFrame({"now": served, "before": served_before}).groupby(out["chain"])
    share, share_before = chain["now"].transform("mean"), chain["before"].transform("mean")
    out["chain_share"] = share
    out["chain_rate"] = (share - share_before) / (1 - share_before + 1e-3)
    out["chain_size"] = np.log(chain["now"].transform("size"))
    return out


def device_context(chargers: pd.DataFrame, cutoff: dt.date) -> pd.DataFrame:
    """One row per existing device: its type, age, and the size and growth of its operator."""
    past = before(chargers, cutoff)
    recent = _last_year(past, cutoff)
    years = (pd.Timestamp(cutoff) - past["date"]).dt.days / 365.25
    size = past["operator"].map(past["operator"].value_counts())
    growth = past["operator"].map(past.loc[recent, "operator"].value_counts()).fillna(0)
    return pd.DataFrame(
        {
            "h3": past["h3"],
            "fast": past["is_fast"].astype(float),
            "power": np.log1p(past["power_kw"].fillna(0)),
            "points": np.log1p(past["points"]),
            "age": np.log1p(years),
            "new": recent.astype(float),
            "operator_size": np.log1p(size.astype(float)),
            "operator_growth": np.log1p(growth),
        }
    )


def _rollout(context: pd.DataFrame) -> pd.Series:
    """Expected number of sites equipped next year if every chain keeps its pace.

    Sites that already have a charger can still get another, so they count half.
    """
    expected = context["chain_rate"].clip(0, 1) * np.where(context["served"] == 1, 0.5, 1.0)
    return expected.groupby(context["h3"]).sum()


def site_features(
    sites: pd.DataFrame, chargers: pd.DataFrame, cutoff: dt.date, cells: list[str]
) -> pd.DataFrame:
    """Site information summed up per hexagon, for models that need one row per hexagon."""
    context = site_context(sites, chargers, cutoff)
    unserved = context[context["served"] == 0]
    out = pd.DataFrame(index=cells)
    counts = unserved.groupby(["h3", "kind"]).size().unstack(fill_value=0)
    for kind in ("supermarkets", "fuel_stations", "hotels", "car_dealers", "diy_stores"):
        if kind in counts:
            out[f"{kind}_unserved"] = counts[kind]
    out["chain_rollout"] = _rollout(context)
    out["chain_rate_max"] = unserved.groupby("h3")["chain_rate"].max()
    out["chain_share_max"] = unserved.groupby("h3")["chain_share"].max()
    devices = device_context(chargers, cutoff).groupby("h3")
    out["operator_growth_max"] = devices["operator_growth"].max()
    out["operator_growth_mean"] = devices["operator_growth"].mean()
    out["operator_size_max"] = devices["operator_size"].max()
    return out.reindex(columns=SITE_FEATURES).fillna(0.0)


def shop_features(
    shops: pd.DataFrame, chargers: pd.DataFrame, cutoff: dt.date, neighbours: NeighbourIndex
) -> pd.DataFrame:
    """The same for the shops in SHOP_KINDS, with separate counts for every kind."""
    context = site_context(shops, chargers, cutoff)
    unserved = context[context["served"] == 0]

    def per_kind(rows: pd.DataFrame) -> pd.DataFrame:
        counts = rows.groupby(["h3", "kind"]).size().unstack(fill_value=0)
        return counts.reindex(index=neighbours.cells, columns=SHOP_KINDS, fill_value=0)

    counts, open_counts = per_kind(context), per_kind(unserved)
    totals = pd.DataFrame(index=neighbours.cells)
    totals["shops"] = counts.sum(axis=1)
    totals["shop_kinds"] = (counts > 0).sum(axis=1)
    totals["shops_ring1"] = neighbours.ring_sum(totals["shops"], 1)
    totals["shops_ring3"] = neighbours.ring_sum(totals["shops"], 3)
    totals["shops_unserved"] = open_counts.sum(axis=1)
    totals["shop_rollout"] = _rollout(context)
    totals["shop_rate_max"] = unserved.groupby("h3")["chain_rate"].max()
    totals["shop_share_max"] = unserved.groupby("h3")["chain_share"].max()
    open_counts = open_counts.add_suffix("_unserved")
    parts = [totals, counts.add_prefix("shop_"), open_counts.add_prefix("shop_")]
    return pd.concat(parts, axis=1)[SHOP_FEATURES].fillna(0.0)
