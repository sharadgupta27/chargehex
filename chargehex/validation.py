"""Evaluation helpers: time split, spatial folds and metrics."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator, Sequence

import h3
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

from chargehex.config import BLOCK_RESOLUTION, SEED


def select_cutoffs(panel: pd.DataFrame, cutoffs: Sequence[dt.date]) -> pd.DataFrame:
    """Rows of the panel for the given cutoff dates."""
    return panel[panel["cutoff"].isin([pd.Timestamp(c) for c in cutoffs])]


def spatial_folds(cells: Sequence[str], n_splits: int = 5) -> np.ndarray:
    """Fold number per hexagon. Hexagons in the same large H3 block share a fold."""
    unique = np.array(sorted(set(cells)))
    blocks = np.array([h3.cell_to_parent(cell, BLOCK_RESOLUTION) for cell in unique])
    folds = np.zeros(len(unique), dtype=int)
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for number, (_, held_out) in enumerate(splitter.split(unique, groups=blocks)):
        folds[held_out] = number
    return pd.Series(folds, index=unique).loc[list(cells)].to_numpy()


def spatial_splits(
    train: pd.DataFrame, valid: pd.DataFrame, n_splits: int = 5
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Train on earlier years in some regions, validate on a later year in unseen regions."""
    train_folds = spatial_folds(train["h3"], n_splits)
    valid_folds = spatial_folds(valid["h3"], n_splits)
    for fold in range(n_splits):
        yield train[train_folds != fold], valid[valid_folds == fold]


def precision_at_k(y_true, scores, k: int = 1000) -> float:
    """Share of true positives among the k highest ranked hexagons."""
    order = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(np.asarray(y_true)[order].mean())


def evaluate(y_true, scores, probabilities: bool = True) -> dict[str, float]:
    """Ranking metrics, plus the Brier score when the scores are probabilities."""
    result = {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        "precision_at_1000": precision_at_k(y_true, scores),
    }
    if probabilities:
        result["brier"] = brier_score_loss(y_true, scores)
    return {name: float(value) for name, value in result.items()}


def best_f1_threshold(y_true, probabilities) -> float:
    """Probability threshold with the highest F1 score."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])
