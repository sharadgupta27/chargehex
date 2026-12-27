import h3
import numpy as np

from chargehex import config
from chargehex.validation import best_f1_threshold, precision_at_k, spatial_folds


def test_spatial_folds_never_split_a_block():
    cells = [h3.latlng_to_cell(lat, 10.0, 7) for lat in np.linspace(47.5, 54.5, 400)]
    folds = spatial_folds(cells)
    seen: dict[str, int] = {}
    for cell, fold in zip(cells, folds, strict=True):
        block = h3.cell_to_parent(cell, config.BLOCK_RESOLUTION)
        assert seen.setdefault(block, fold) == fold
    assert len(set(folds)) == 5


def test_precision_at_k():
    assert precision_at_k([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], k=2) == 0.5


def test_best_f1_threshold_separates_perfect_scores():
    assert best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9]) == 0.7
