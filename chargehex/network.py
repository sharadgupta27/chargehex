"""Travel cost over a graph of neighbouring hexagons.

Routing on every German street needs a multi-gigabyte map. Here hexagons are nodes, neighbours
are linked, and links along motorways or trunk roads are faster. That is precise enough to tell
well connected places from remote ones.
"""

from __future__ import annotations

import h3
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from chargehex.grid import NeighbourIndex, to_cell

SPEED_KMH = {"motorway": 110.0, "trunk": 80.0, "other": 50.0}
DETOUR_FACTOR = 1.3  # roads are longer than the straight line between two hexagon centres
MIN_ROAD_KM = 0.5  # shorter pieces only touch the hexagon's edge
MAX_MINUTES = 240.0  # cap for hexagons with no connection, such as islands
STEP_KM = 0.2  # spacing of the points used to assign road length to hexagons


def road_km_per_cell(roads: list[dict], cells: list[str]) -> pd.DataFrame:
    """Kilometres of motorway and trunk road in each hexagon (each carriageway counts)."""
    totals: dict[tuple[str, str], float] = {}
    for road in roads:
        kind = road["tags"]["highway"]
        points = [(p["lat"], p["lon"]) for p in road["geometry"] if p]
        for start, end in zip(points, points[1:], strict=False):
            length = h3.great_circle_distance(start, end, unit="km")
            pieces = max(1, int(np.ceil(length / STEP_KM)))
            for i in range(pieces):
                t = (i + 0.5) / pieces
                lat = start[0] + t * (end[0] - start[0])
                lon = start[1] + t * (end[1] - start[1])
                key = (to_cell(lat, lon), kind)
                totals[key] = totals.get(key, 0.0) + length / pieces
    out = pd.DataFrame(0.0, index=cells, columns=["motorway_km", "trunk_km"])
    if totals:
        table = pd.Series(totals).unstack(fill_value=0.0).reindex(cells, fill_value=0.0)
        for kind in table.columns:
            out[f"{kind}_km"] = table[kind]
    return out


class HexNetwork:
    """Sparse graph of neighbouring hexagons, weighted by approximate driving minutes."""

    def __init__(self, neighbours: NeighbourIndex, road_km: pd.DataFrame):
        self.road_km = road_km
        rows, cols = neighbours.disk(1)
        lat, lon = np.radians([h3.cell_to_latlng(c) for c in neighbours.cells]).T
        # Neighbours are about 2 km apart, so a flat approximation is accurate.
        dx = (lon[rows] - lon[cols]) * np.cos((lat[rows] + lat[cols]) / 2)
        km = 6371.0 * np.hypot(dx, lat[rows] - lat[cols])
        speed = np.full(len(rows), SPEED_KMH["other"])
        for kind in ("trunk", "motorway"):  # motorway last, so that it wins
            has_road = road_km[f"{kind}_km"].to_numpy() >= MIN_ROAD_KM
            speed[has_road[rows] & has_road[cols]] = SPEED_KMH[kind]
        minutes = km * DETOUR_FACTOR / speed * 60
        size = len(neighbours.cells)
        self._graph = csr_matrix((minutes, (rows, cols)), shape=(size, size))

    def minutes_to_nearest(self, sources: np.ndarray) -> np.ndarray:
        """Minutes from every hexagon to its nearest source hexagon."""
        if len(sources) == 0:
            return np.full(self._graph.shape[0], MAX_MINUTES)
        minutes = dijkstra(self._graph, directed=False, indices=sources, min_only=True)
        return np.minimum(minutes, MAX_MINUTES)
