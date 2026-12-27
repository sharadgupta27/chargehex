"""National and state borders from the BKG download."""

from __future__ import annotations

import zipfile

import geopandas as gpd

from chargehex.config import RAW_DIR


def read_layer(name: str) -> gpd.GeoDataFrame:
    """Read one BKG layer in WGS84, land areas only (GF = 4 excludes territorial waters)."""
    archive = RAW_DIR / "vg250.gpkg.zip"
    with zipfile.ZipFile(archive) as files:
        member = next(n for n in files.namelist() if n.endswith(".gpkg"))
    layer = gpd.read_file(f"/vsizip/{archive.as_posix()}/{member}", layer=name)
    return layer[layer["GF"] == 4].to_crs(4326)
