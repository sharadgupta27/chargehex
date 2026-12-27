"""Train the final ChargeHex models: LightGBM blended with a neural network (SiteNet).

Settings were chosen in notebook.ipynb and deep_learning.ipynb on the 2024 cutoff. This script
  1. picks the decision threshold on the 2024 cutoff,
  2. trains on 2022-2024 and reports the score on the 2025 test cutoff,
  3. refits on every cutoff and saves model.bin (used by the service) and network.pt.

The service needs one forecast per hexagon and its inputs never change between trainings. So the
network's forecast is calculated here and stored in model.bin, and the service runs without PyTorch.

Usage: uv run python train.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from chargehex import config
from chargehex.blend import blend
from chargehex.config import FEATURES, SITE_FEATURES, TARGET
from chargehex.deep import SiteNetEnsemble, Snapshot, make_snapshots
from chargehex.validation import best_f1_threshold, evaluate

log = logging.getLogger("train")

COLUMNS = FEATURES + SITE_FEATURES

PARAMS = {
    "learning_rate": 0.03,
    "n_estimators": 300,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "random_state": config.SEED,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def fit_trees(rows: pd.DataFrame) -> lgb.LGBMClassifier:
    """Fit LightGBM on a slice of the panel."""
    return lgb.LGBMClassifier(**PARAMS).fit(rows[COLUMNS], rows[TARGET])


def fit_and_score(train: list[Snapshot], new: Snapshot) -> dict[str, np.ndarray]:
    """Probabilities for one later cutoff, from both models and from their blend."""
    trees = fit_trees(pd.concat([s.table for s in train]))
    scores = {
        "lightgbm": trees.predict_proba(new.table[COLUMNS])[:, 1],
        "network": SiteNetEnsemble().fit(train).predict_proba(new),
    }
    return scores | {"blend": blend(scores["lightgbm"], scores["network"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=config.MODEL_PATH)
    parser.add_argument("--network-output", type=Path, default=config.NETWORK_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    sites = pd.read_parquet(config.SITES_PATH)
    chargers = pd.read_parquet(config.CHARGERS_PATH)
    *train, valid, test = make_snapshots(pd.read_parquet(config.PANEL_PATH), sites, chargers)
    [latest] = make_snapshots(pd.read_parquet(config.LATEST_PATH), sites, chargers)
    if (valid.cutoff.date(), test.cutoff.date()) != (config.VALID_CUTOFF, config.TEST_CUTOFF):
        raise ValueError("The panel's cutoffs do not match chargehex/config.py")

    scores = fit_and_score(train, valid)
    y_valid = valid.table[TARGET]
    threshold = best_f1_threshold(y_valid, scores["blend"])
    metrics = {f"validation_2024_{k}": evaluate(y_valid, v) for k, v in scores.items()}

    scores = fit_and_score([*train, valid], test)
    y_test = test.table[TARGET]
    metrics |= {f"test_2025_{k}": evaluate(y_test, v) for k, v in scores.items()}
    flagged = scores["blend"] >= threshold
    metrics["test_2025"] = metrics.pop("test_2025_blend") | {
        "precision_at_threshold": float(y_test[flagged].mean()),
        "recall_at_threshold": float(y_test[flagged].sum() / y_test.sum()),
    }
    metrics["population_ranking_2025"] = evaluate(y_test, test.table["population"], False)
    for name, values in metrics.items():
        log.info("%s: %s", name, {k: round(v, 4) for k, v in values.items()})
    log.info("decision threshold: %.4f", threshold)

    known = [*train, valid, test]
    network = SiteNetEnsemble().fit(known)
    network.save(args.network_output)
    bundle = {
        "model": fit_trees(pd.concat([s.table for s in known])),
        "features": COLUMNS,
        "network_probability": pd.Series(
            network.predict_proba(latest).astype("float32"), index=latest.table["h3"]
        ),
        "network_cutoff": latest.cutoff,
        "threshold": threshold,
        "metrics": metrics,
        "trained_on": [str(s.cutoff.date()) for s in known],
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    with args.output.open("wb") as file:
        pickle.dump(bundle, file)
    for path in (args.output, args.network_output):
        log.info("saved %s (%.1f MB)", path, path.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
