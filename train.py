"""Train the final ChargeHex model and save it to model.bin.

Settings were chosen in notebook.ipynb on the 2024 cutoff. This script
  1. picks the decision threshold on the 2024 cutoff,
  2. trains on 2022-2024 and reports the score on the 2025 test cutoff,
  3. refits on every cutoff and saves the model used for the live forecast.

Usage: uv run python train.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from chargehex import config
from chargehex.config import FEATURES, TARGET
from chargehex.validation import best_f1_threshold, evaluate, select_cutoffs

log = logging.getLogger("train")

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


def fit(rows: pd.DataFrame) -> lgb.LGBMClassifier:
    """Fit the final model on a slice of the panel."""
    return lgb.LGBMClassifier(**PARAMS).fit(rows[FEATURES], rows[TARGET])


def score(model: lgb.LGBMClassifier, rows: pd.DataFrame) -> pd.Series:
    """Probability of a new device within 12 months."""
    return pd.Series(model.predict_proba(rows[FEATURES])[:, 1], index=rows.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=config.MODEL_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    panel = pd.read_parquet(config.PANEL_PATH)
    train = select_cutoffs(panel, config.TRAIN_CUTOFFS)
    valid = select_cutoffs(panel, [config.VALID_CUTOFF])
    test = select_cutoffs(panel, [config.TEST_CUTOFF])
    log.info("rows: %d train, %d validation, %d test", len(train), len(valid), len(test))

    valid_scores = score(fit(train), valid)
    threshold = best_f1_threshold(valid[TARGET], valid_scores)
    metrics = {"validation_2024": evaluate(valid[TARGET], valid_scores)}

    test_scores = score(fit(pd.concat([train, valid])), test)
    flagged = test_scores >= threshold
    metrics["test_2025"] = evaluate(test[TARGET], test_scores) | {
        "precision_at_threshold": float(test.loc[flagged, TARGET].mean()),
        "recall_at_threshold": float(test.loc[flagged, TARGET].sum() / test[TARGET].sum()),
    }
    metrics["population_ranking_2025"] = evaluate(test[TARGET], test["population"], False)
    for name, values in metrics.items():
        log.info("%s: %s", name, {k: round(v, 4) for k, v in values.items()})
    log.info("decision threshold: %.4f", threshold)

    bundle = {
        "model": fit(panel),
        "features": FEATURES,
        "threshold": threshold,
        "metrics": metrics,
        "trained_on": [str(c) for c in config.PANEL_CUTOFFS],
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    with args.output.open("wb") as file:
        pickle.dump(bundle, file)
    log.info("saved %s (%.1f MB)", args.output, args.output.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
