"""Download every raw input into data/raw/ (about 300 MB). Existing files are kept.

Usage: uv run python scripts/download_data.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.errors import RasterioIOError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chargehex import config

log = logging.getLogger("download")
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "chargehex-data-preparation/0.1"  # Overpass rejects empty agents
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


if __name__ == "__main__":
    main()
