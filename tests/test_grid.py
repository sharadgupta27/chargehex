"""The hexagon list must depend on the border only, never on chargers."""

import inspect

import h3
import numpy as np
import pandas as pd
import shapely

from chargehex.grid import NeighbourIndex, build_universe, to_cell

HAMBURG = (53.5511, 9.9937)
SQUARE = shapely.box(9.8, 53.4, 10.2, 53.7)


def test_to_cell_uses_project_resolution():
    assert h3.get_resolution(to_cell(*HAMBURG)) == 7


def test_universe_covers_every_point_of_the_polygon():
    cells = set(build_universe(SQUARE))
    rng = np.random.default_rng(0)
    points = zip(rng.uniform(53.4, 53.7, 500), rng.uniform(9.8, 10.2, 500), strict=True)
    assert all(to_cell(lat, lon) in cells for lat, lon in points)


def test_universe_takes_no_charger_input():
    assert list(inspect.signature(build_universe).parameters) == ["geometry", "resolution"]


def test_ring_sum_matches_direct_calculation():
    cells = build_universe(SQUARE)
    values = pd.Series(np.arange(len(cells), dtype=float), index=cells)
    result = NeighbourIndex(cells).ring_sum(values, 2)
    for i in (0, len(cells) // 2):
        ring = [c for c in h3.grid_disk(cells[i], 2) if c in values.index and c != cells[i]]
        assert result[i] == values[ring].sum()
