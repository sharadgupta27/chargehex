"""Combine two probability forecasts by averaging them in log-odds."""

from __future__ import annotations

import numpy as np


def logit(probability) -> np.ndarray:
    """Log-odds of a probability, safe at 0 and 1."""
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(first, second) -> np.ndarray:
    """Equal-weight average in log-odds. No weight is fitted, so nothing can overfit."""
    return 1 / (1 + np.exp(-(logit(first) + logit(second)) / 2))
