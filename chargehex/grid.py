"""H3 helpers: the hexagon list, coordinate lookup and sums over neighbouring hexagons."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import h3
import numpy as np
import pandas as pd

from chargehex.config import RESOLUTION


def to_cell(lat: float, lon: float, resolution: int = RESOLUTION) -> str:
    """Return the H3 cell that contains a WGS84 coordinate."""
    return h3.latlng_to_cell(lat, lon, resolution)


def to_cells(lats: Iterable[float], lons: Iterable[float]) -> list[str]:
    """Like `to_cell`, for many coordinates."""
    return [to_cell(lat, lon) for lat, lon in zip(lats, lons, strict=True)]


def build_universe(geometry, resolution: int = RESOLUTION) -> list[str]:
    """All hexagons that touch a (multi)polygon, sorted.

    The list depends on the national border only. If it depended on charger locations, being on
    the list would itself reveal which areas receive chargers.
    """
    shape = h3.geo_to_h3shape(geometry)
    return sorted(h3.polygon_to_cells_experimental(shape, resolution, contain="overlap"))


class NeighbourIndex:
    """Precomputed neighbour positions, for fast sums over rings of hexagons."""

    def __init__(self, cells: Sequence[str]):
        self.cells = list(cells)
        self.position = {cell: i for i, cell in enumerate(self.cells)}
        self._disks: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def disk(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Index pairs (hexagon, neighbour) up to distance k, without the hexagon itself."""
        if k not in self._disks:
            rows, cols = [], []
            for i, cell in enumerate(self.cells):
                for neighbour in h3.grid_disk(cell, k):
                    j = self.position.get(neighbour)
                    if j is not None and j != i:
                        rows.append(i)
                        cols.append(j)
            self._disks[k] = (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64))
        return self._disks[k]

    def ring_sum(self, values: pd.Series, k: int) -> np.ndarray:
        """Sum of `values` over the neighbours within k steps, excluding the hexagon itself."""
        rows, cols = self.disk(k)
        weights = values.to_numpy(dtype=float)[cols]
        return np.bincount(rows, weights=weights, minlength=len(self.cells))

    def ring_mean(self, values: pd.Series, k: int) -> np.ndarray:
        """Mean of `values` over the neighbours within k steps, excluding the hexagon itself."""
        counts = np.bincount(self.disk(k)[0], minlength=len(self.cells))
        return self.ring_sum(values, k) / np.maximum(counts, 1)
