"""Download every raw input into data/raw/ (about 800 MB, 2 hours or more). Existing files are kept.

Usage: uv run python scripts/download_data.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import requests
import shapely
from rasterio.errors import RasterioIOError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chargehex import config
from chargehex.borders import read_layer

log = logging.getLogger("download")
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "chargehex-data-preparation/0.1"  # Overpass rejects empty agents
SHOP_COLUMNS = "::type,::id,::lat,::lon,shop,brand,operator,name"
SHOP_HEADER = SHOP_COLUMNS.replace("::", "@").replace(",", "\t")
PAUSE_SECONDS = 8  # between requests for shops: Overpass is free and shared
WORLDCOVER_FACTOR = 8  # read the 80 m overview instead of the 10 m original


def download(url: str, target: Path) -> None:
    """Stream a file to disk. A partial download never keeps the final name."""
    if target.exists():
        log.info("exists   %s", target.name)
        return
    partial = target.with_suffix(target.suffix + ".part")
    with SESSION.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
    partial.replace(target)
    log.info("saved    %s (%.1f MB)", target.name, target.stat().st_size / 1e6)


def overpass(query: str, target: Path, attempts: int = 6) -> None:
    """Run an Overpass query and save the JSON answer, retrying when the server is busy."""
    if target.exists():
        log.info("exists   %s", target.name)
        return
    for attempt in range(1, attempts + 1):
        try:
            response = SESSION.post(config.OVERPASS_URL, data={"data": query}, timeout=600)
            response.raise_for_status()
            payload = response.json()
            # Overpass can report a timeout inside a normal looking answer.
            if "remark" in payload or not payload["elements"]:
                raise ValueError(payload.get("remark", "empty answer"))
        except (requests.RequestException, ValueError) as error:
            log.warning("attempt %d for %s failed: %s", attempt, target.name, str(error)[:150])
            time.sleep(30 * attempt)
            continue
        target.write_text(json.dumps(payload), encoding="utf-8")
        log.info("saved    %s (%d elements)", target.name, len(payload["elements"]))
        time.sleep(10)  # be polite to a free, shared service
        return
    raise RuntimeError(f"Overpass query for {target.name} failed {attempts} times")


def shops_in_tile(cutoff, tile: tuple[float, float, float, float], depth: int = 0) -> list[str]:
    """Rows for every shop in a tile (south, west, north, east) on the map at a date.

    The server cuts off answers after a minute, so a tile that fails is split into four.
    """
    box = ",".join(str(edge) for edge in tile)
    query = (
        f'[out:csv({SHOP_COLUMNS};true;"\\t")][timeout:55][date:"{cutoff}T00:00:00Z"];'
        f"nwr[shop]({box});out center;"
    )
    for attempt in range(1, 4):
        try:
            response = SESSION.post(config.OVERPASS_URL, data={"data": query}, timeout=90)
            response.raise_for_status()
            text = response.content.decode("utf-8").strip("\n")
            # Some names span several lines: only a line starting with an object is a new row.
            header, *lines = re.split(r"\n(?=(?:node|way|relation)\t\d+\t)", text)
            lines = [line.replace("\n", " ") for line in lines]
            rows = [line for line in lines if line.count("\t") == SHOP_HEADER.count("\t")]
            # Error pages also answer with status 200. A few names contain a stray tab.
            if header != SHOP_HEADER or len(lines) - len(rows) > 5 + 0.001 * len(lines):
                raise ValueError(f"unexpected answer: {' '.join(lines)[-150:]!r}")
            time.sleep(PAUSE_SECONDS)
            return rows
        except (requests.RequestException, ValueError) as error:
            log.warning("attempt %d, tile %s on %s: %s", attempt, box, cutoff, str(error)[:150])
            if "prematurely" in str(error) and depth < 3:
                break
            time.sleep(300 * attempt)  # the server asks heavy users to slow down
    else:
        raise RuntimeError(f"Shops in tile {box} on {cutoff} could not be downloaded")
    south, west, north, east = tile
    lat, lon = (south + north) / 2, (west + east) / 2
    quarters = [
        (south, west, lat, lon),
        (south, lon, lat, east),
        (lat, west, north, lon),
        (lat, lon, north, east),
    ]
    return [row for quarter in quarters for row in shops_in_tile(cutoff, quarter, depth + 1)]


def download_shops(cutoff, target: Path) -> None:
    """Save every shop in and around Germany on the map at a date."""
    if target.exists():
        log.info("exists   %s", target.name)
        return
    germany = read_layer("vg250_sta").union_all()
    west, south, east, north = (int(edge) for edge in germany.bounds)
    parts = config.RAW_DIR / "shop_tiles"  # so that a restart repeats nothing
    parts.mkdir(exist_ok=True)
    rows: set[str] = set()  # a shop on the edge of two tiles is reported twice
    for lat in range(south, north + 1):
        for lon in range(west, east + 1):
            if not germany.intersects(shapely.box(lon, lat, lon + 1, lat + 1)):
                continue
            part = parts / f"{cutoff}_{lat}_{lon}.tsv"
            if not part.exists():
                found = shops_in_tile(cutoff, (lat, lon, lat + 1, lon + 1))
                part.write_text("\n".join(found), encoding="utf-8", newline="\n")
            rows.update(part.read_text(encoding="utf-8").split("\n"))
    rows.discard("")
    target.write_text(
        "\n".join([SHOP_HEADER, *sorted(rows)]) + "\n", encoding="utf-8", newline="\n"
    )
    for part in parts.glob(f"{cutoff}_*.tsv"):
        part.unlink()
    log.info("saved    %s (%d shops)", target.name, len(rows))


def osm_queries() -> dict[str, str]:
    """One dated points-of-interest query per cutoff, and one for the major road network."""
    area = 'area["ISO3166-1"="DE"][admin_level=2]->.de;'
    queries = {}
    for cutoff in [*config.PANEL_CUTOFFS, config.LATEST_CUTOFF]:
        selectors = "".join(f'nwr["{k}"="{v}"](area.de);' for k, v in config.POI_TAGS.values())
        header = f'[out:json][timeout:500][maxsize:1500000000][date:"{cutoff}T00:00:00Z"];'
        queries[f"osm_poi_{cutoff}.json"] = f"{header}{area}({selectors});out center;"
    first = config.PANEL_CUTOFFS[0]  # roads change slowly, so the oldest cutoff serves all years
    header = f'[out:json][timeout:500][maxsize:1500000000][date:"{first}T00:00:00Z"];'
    roads = 'way["highway"~"^(motorway|trunk)$"](area.de);'
    queries["osm_roads.json"] = f"{header}{area}{roads}out tags geom;"
    return queries


def download_worldcover(tile: str) -> None:
    """Save a reduced resolution copy of a land cover tile, read from its built-in overview."""
    target = config.RAW_DIR / f"worldcover_{tile}.tif"
    if target.exists():
        log.info("exists   %s", target.name)
        return
    try:
        with rasterio.open(config.WORLDCOVER_URL.format(tile=tile)) as source:
            height, width = source.height // WORLDCOVER_FACTOR, source.width // WORLDCOVER_FACTOR
            data = source.read(1, out_shape=(height, width))
            transform = source.transform * source.transform.scale(
                source.width / width, source.height / height
            )
            crs = source.crs
    except RasterioIOError as error:
        if "404" not in str(error):  # anything else is a real failure and must not go unnoticed
            raise
        log.info("no tile  %s (open sea)", tile)
        return
    profile = {"driver": "GTiff", "height": height, "width": width, "count": 1, "crs": crs}
    with rasterio.open(
        target, "w", dtype=np.uint8, transform=transform, compress="deflate", **profile
    ) as out:
        out.write(data, 1)
    log.info("saved    %s", target.name)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("rasterio").setLevel(logging.CRITICAL)  # hide notes about AWS sign-in
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    download(config.REGISTER_URL, config.RAW_DIR / "charging_register.csv")
    download(config.BOUNDARIES_URL, config.RAW_DIR / "vg250.gpkg.zip")
    for name, file in config.CENSUS_FILES.items():
        download(f"{config.CENSUS_BASE_URL}/{file}", config.RAW_DIR / f"census_{name}.zip")
    for tile in config.WORLDCOVER_TILES:
        download_worldcover(tile)
    for name, query in osm_queries().items():
        overpass(query, config.RAW_DIR / name)
    for cutoff in [*config.PANEL_CUTOFFS, config.LATEST_CUTOFF]:
        download_shops(cutoff, config.RAW_DIR / f"osm_shops_{cutoff}.tsv")


if __name__ == "__main__":
    main()
