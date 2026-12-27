"""Turn the raw downloads into the tables used for training and serving.

Usage: uv run python scripts/build_features.py
"""

from __future__ import annotations

import csv
import json
import logging
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.features import rasterize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chargehex import config, features, sites
from chargehex.borders import read_layer
from chargehex.grid import NeighbourIndex, build_universe, to_cells
from chargehex.network import HexNetwork, road_km_per_cell

log = logging.getLogger("build")

REGISTER_COLUMNS = {
    "Ladeeinrichtungs-ID": "device_id",
    "Betreiber": "operator",
    "Art der Ladeeinrichtung": "kind",
    "Anzahl Ladepunkte": "points",
    "Nennleistung Ladeeinrichtung [kW]": "power_kw",
    "Inbetriebnahmedatum": "date",
    "Breitengrad": "lat",
    "Längengrad": "lon",
}
CENSUS_SUBCELLS = 4  # split each 1 km cell into 4 x 4 points to share it between hexagons
WORLDCOVER_CLASSES = {"tree_share": 10, "crop_share": 40, "built_share": 50}


def load_chargers() -> pd.DataFrame:
    """Read and clean the charging register."""
    raw = pd.read_csv(
        config.RAW_DIR / "charging_register.csv",
        sep=";",
        decimal=",",
        skiprows=10,
        encoding="utf-8-sig",
        usecols=list(REGISTER_COLUMNS),
        dtype={"Inbetriebnahmedatum": str},
        low_memory=False,
    ).rename(columns=REGISTER_COLUMNS)
    raw["date"] = pd.to_datetime(raw["date"], format="%d.%m.%Y")
    raw["is_fast"] = raw["kind"].str.startswith("Schnell")
    clean = raw.drop_duplicates("device_id").dropna(subset=["date", "lat", "lon"])
    clean = clean.assign(h3=to_cells(clean["lat"], clean["lon"]))
    log.info("register: %d rows, %d after cleaning", len(raw), len(clean))
    columns = ["h3", "lat", "lon", "date", "is_fast", "points", "power_kw", "operator"]
    return clean[columns].sort_values(["date", "h3"]).reset_index(drop=True)


def load_census(name: str) -> pd.DataFrame:
    """Read a 1 km census table. A dash marks 'none' or a value withheld for privacy."""
    with zipfile.ZipFile(config.RAW_DIR / f"census_{name}.zip") as files:
        member = next(n for n in files.namelist() if "1km" in n and n.endswith(".csv"))
        with files.open(member) as file:
            table = pd.read_csv(
                file, sep=";", decimal=",", na_values=["–", "-"], encoding_errors="replace"
            )
    return table.set_index("GITTER_ID_1km")


def census_features(cells: list[str]) -> pd.DataFrame:
    """Residents and socio-economic averages per hexagon."""
    pop = load_census("population")
    rent, dwellings = load_census("rent"), load_census("dwellings")
    grid = pd.DataFrame({"x": pop["x_mp_1km"], "y": pop["y_mp_1km"], "residents": pop["Einwohner"]})
    grid["rent"] = rent["durchschnMieteQM"]
    grid["rented"] = rent["AnzahlWohnungen"]
    grid["ownership"] = load_census("ownership")["Eigentuemerquote"]
    grid["age"] = load_census("age")["Durchschnittsalter"]
    apartments = [c for c in dwellings.columns if c.startswith("MFH")]
    grid["dwellings"] = dwellings["Insgesamt_Wohnungen"]
    grid["apartments"] = dwellings[apartments].sum(axis=1)
    log.info("census: %d cells, %.1f million residents", len(grid), grid["residents"].sum() / 1e6)

    # Spread each 1 km cell over the hexagons it overlaps.
    step = 1000 / CENSUS_SUBCELLS
    offsets = (np.arange(CENSUS_SUBCELLS) + 0.5) * step - 500
    to_wgs84 = Transformer.from_crs(3035, 4326, always_xy=True)
    parts = []
    for dx in offsets:
        for dy in offsets:
            lon, lat = to_wgs84.transform(grid["x"] + dx, grid["y"] + dy)
            parts.append(grid.assign(h3=to_cells(lat, lon)))
    points = pd.concat(parts, ignore_index=True)

    def weighted_mean(value: str, weight: str) -> pd.Series:
        known = points[[value, weight]].notna().all(axis=1) & (points[weight] > 0)
        rows = points[known]
        total = (rows[value] * rows[weight]).groupby(rows["h3"]).sum()
        return total / rows.groupby("h3")[weight].sum()

    sums = points.groupby("h3")[["residents", "dwellings", "apartments"]].sum()
    sums /= CENSUS_SUBCELLS**2
    out = pd.DataFrame(index=cells)
    out["residents"] = sums["residents"].reindex(cells, fill_value=0.0)
    out["rent_eur_m2"] = weighted_mean("rent", "rented")  # weight: rented dwellings
    out["ownership_pct"] = weighted_mean("ownership", "dwellings")
    out["mean_age"] = weighted_mean("age", "residents")
    # Privacy noise is added to each census count separately, so the parts can exceed the total.
    share = sums["apartments"] / sums["dwellings"].where(sums["dwellings"] > 0)
    out["apartment_share"] = share.clip(upper=1.0)
    return out


def load_pois() -> pd.DataFrame:
    """Dated OpenStreetMap points of interest: one row per object and snapshot."""
    kind_of = {tag: kind for kind, tag in config.POI_TAGS.items()}
    frames = []
    for cutoff in [*config.PANEL_CUTOFFS, config.LATEST_CUTOFF]:
        text = (config.RAW_DIR / f"osm_poi_{cutoff}.json").read_text(encoding="utf-8")
        rows = []
        for element in json.loads(text)["elements"]:
            position = element.get("center", element)  # areas carry a centre, nodes do not
            for (key, value), kind in kind_of.items():
                if element["tags"].get(key) == value and "lat" in position:
                    brand = sites.brand_of(element["tags"])
                    rows.append((kind, brand, position["lat"], position["lon"]))
        frame = pd.DataFrame(rows, columns=["kind", "brand", "lat", "lon"])
        frame["h3"] = to_cells(frame["lat"], frame["lon"])
        frames.append(frame.assign(snapshot=pd.Timestamp(cutoff)))
        log.info("points of interest on %s: %d", cutoff, len(frame))
    return pd.concat(frames, ignore_index=True)


def load_shops(cells: set[str]) -> pd.DataFrame:
    """Every shop that load_pois does not cover: one row per shop and snapshot."""
    covered = {value for key, value in config.POI_TAGS.values() if key == "shop"}
    frames = []
    for cutoff in [*config.PANEL_CUTOFFS, config.LATEST_CUTOFF]:
        raw = pd.read_csv(
            config.RAW_DIR / f"osm_shops_{cutoff}.tsv",
            sep="\t",
            quoting=csv.QUOTE_NONE,
            keep_default_na=False,
            dtype={"@lat": float, "@lon": float},
        )
        raw = raw[~raw["shop"].isin(covered)]
        kind = raw["shop"].replace("chemist", "drugstores")  # OpenStreetMap's word for them
        tags = raw[["brand", "operator", "name"]].to_dict("records")
        frame = pd.DataFrame(
            {
                "h3": to_cells(raw["@lat"], raw["@lon"]),
                "kind": kind.where(kind.isin(config.SHOP_KINDS), "other_shops"),
                "brand": [sites.shop_brand_of(k, t) for k, t in zip(kind, tags, strict=True)],
                "lat": raw["@lat"].round(5),
                "lon": raw["@lon"].round(5),
                "snapshot": pd.Timestamp(cutoff),
            }
        )
        frame = frame[frame["h3"].isin(cells)].reset_index(drop=True)
        # Names of independent shops are not needed, and dropping them keeps the file small.
        frame["brand"] = sites.chain_ids(frame).str.split("|").str[1]
        frames.append(frame)
        log.info("other shops on %s: %d", cutoff, len(frame))
    return pd.concat(frames, ignore_index=True)


def land_cover_features(cells: list[str], neighbours: NeighbourIndex) -> pd.DataFrame:
    """Share of built-up, tree and crop pixels per hexagon, from ESA WorldCover 2021."""
    polygons = np.array(
        [shapely.Polygon([(x, y) for y, x in h3.cell_to_boundary(c)]) for c in cells]
    )
    tree = shapely.STRtree(polygons)
    counts = np.zeros((len(cells), 256))
    for path in sorted(config.RAW_DIR.glob("worldcover_*.tif")):
        with rasterio.open(path) as source:
            inside = tree.query(shapely.box(*source.bounds), predicate="intersects")
            if len(inside) == 0:
                continue
            shapes = ((polygons[i], int(i) + 1) for i in inside)
            labels = rasterize(
                shapes, out_shape=source.shape, transform=source.transform, dtype="int32"
            )
            classes = source.read(1)
        covered = labels > 0
        pairs = (labels[covered].astype(np.int64) - 1) * 256 + classes[covered]
        counts += np.bincount(pairs, minlength=counts.size).reshape(counts.shape)
    valid = counts[:, 1:].sum(axis=1)  # class 0 means no data
    out = pd.DataFrame(index=cells)
    for name, code in WORLDCOVER_CLASSES.items():
        out[name] = counts[:, code] / np.maximum(valid, 1)
    out["built_share_ring1"] = neighbours.ring_mean(out["built_share"], 1)
    log.info("land cover: %d hexagons without any pixel", int((valid == 0).sum()))
    return out


def state_names(cells: list[str]) -> list[str]:
    """Federal state that contains (or is nearest to) each hexagon centre."""
    states = read_layer("vg250_lan").to_crs(25832)[["GEN", "geometry"]]
    lat, lon = np.array([h3.cell_to_latlng(c) for c in cells]).T
    centres = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326).to_crs(25832)
    joined = gpd.sjoin_nearest(centres, states)
    return joined.loc[~joined.index.duplicated(), "GEN"].tolist()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    cells = build_universe(read_layer("vg250_sta").union_all())
    neighbours = NeighbourIndex(cells)
    log.info("grid: %d hexagons", len(cells))

    chargers = load_chargers()
    inside = chargers["h3"].isin(neighbours.position)
    log.info("register: %d devices outside the grid dropped", int((~inside).sum()))
    chargers = chargers[inside].reset_index(drop=True)
    chargers.to_parquet(config.CHARGERS_PATH, index=False, compression="zstd")

    pois = load_pois()
    pois = pois[pois["h3"].isin(neighbours.position)].reset_index(drop=True)
    pois.astype({"kind": "category", "brand": "category"}).to_parquet(
        config.SITES_PATH, index=False, compression="zstd"
    )
    shops = load_shops(set(cells))
    shops.sort_values(["h3", "kind", "brand", "lat", "lon", "snapshot"]).astype(
        {"h3": "category", "kind": "category", "brand": "category"}
    ).to_parquet(config.SHOPS_PATH, index=False, compression="zstd")
    census = census_features(cells)
    pop = features.population(census.pop("residents"), neighbours)
    land = land_cover_features(cells, neighbours)
    roads = json.loads((config.RAW_DIR / "osm_roads.json").read_text(encoding="utf-8"))
    hex_network = HexNetwork(neighbours, road_km_per_cell(roads["elements"], cells))
    states = pd.Series(pd.Categorical(state_names(cells)), index=cells, name="state")

    def snapshot(cutoff) -> pd.DataFrame:
        history = features.charging_history(chargers, cutoff, neighbours)
        poi = features.points_of_interest(pois, cutoff, neighbours)
        access = features.network_access(hex_network, history, poi, pop)
        site = sites.site_features(pois, chargers, cutoff, cells)
        shop = sites.shop_features(shops, chargers, cutoff, neighbours)
        table = pd.concat([history, pop, census, poi, land, access, site, shop], axis=1)
        table = table[config.ALL_FEATURES].astype("float32")
        table.insert(0, "state", states)
        table.insert(0, "cutoff", pd.Timestamp(cutoff))
        return table

    panel = []
    for cutoff in config.PANEL_CUTOFFS:
        table = snapshot(cutoff)
        table[config.TARGET] = features.make_target(chargers, cutoff, cells).astype("int8")
        log.info("cutoff %s: %.2f%% positive", cutoff, 100 * table[config.TARGET].mean())
        panel.append(table.rename_axis("h3").reset_index())
    pd.concat(panel, ignore_index=True).to_parquet(
        config.PANEL_PATH, index=False, compression="zstd"
    )
    snapshot(config.LATEST_CUTOFF).rename_axis("h3").reset_index().to_parquet(
        config.LATEST_PATH, index=False, compression="zstd"
    )
    for path in sorted(config.PROCESSED_DIR.glob("*.parquet")):
        log.info("wrote %s (%.1f MB)", path.name, path.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
