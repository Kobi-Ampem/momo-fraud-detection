"""Experiment 3b: handling 0.18% fraud. No weighting, class weights, or undersampling.

Ranking (PR-AUC) and probability quality (Brier score, mean score against the real fraud rate)
on validation. Each setting is trained in two row orders; the spread is the noise floor.
"""
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss

from fraud import dataset, features, metrics, models

ROOT = Path(__file__).resolve().parent.parent


def main():
    pq = ROOT / "data/paysim.parquet"
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    pos, neg = int(train.y.sum()), int((train.y == 0).sum())
    rng = np.random.default_rng(0)
    keep = (train.y == 1) | (rng.random(len(train.y)) < 0.1)  # 10% of honest rows
    settings = {
        "no weighting": (slice(None), None),
        f"class weight {neg // pos} (neg/pos)": (slice(None), np.where(train.y == 1, neg / pos, 1.0)),
        "class weight 10": (slice(None), np.where(train.y == 1, 10.0, 1.0)),
        "undersample honest to 10%": (keep, None),
    }
    print(f"validation fraud rate {val.y.mean():.4f}")
    print("| setting | training rows | val PR-AUC (2 orders) | Brier | mean score | seconds |")
    print("|---|---|---|---|---|---|")
    for name, (rows, w) in settings.items():
        X, y = train.X[rows], train.y[rows]
        w = None if w is None else w[rows]
        aps, scores = [], None
        start = time.time()
        for order in range(2):
            perm = np.random.default_rng(order + 10).permutation(len(y)) if order else np.arange(len(y))
            b = models.lgbm(X[perm], y[perm], features.DEPLOYABLE,
                            weight=None if w is None else w[perm])
            s = b.predict(val.X)
            aps.append(metrics.pr_auc(val.y, s))
            scores = s if scores is None else scores
        took = (time.time() - start) / 2
        print(f"| {name} | {len(y):,} | {min(aps):.4f} to {max(aps):.4f} | "
              f"{brier_score_loss(val.y, scores):.5f} | {scores.mean():.4f} | {took:.0f} |", flush=True)


if __name__ == "__main__":
    main()
