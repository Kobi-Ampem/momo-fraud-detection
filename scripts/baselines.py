"""Experiment 1a: baselines on the validation window (the test window is not touched here)."""
from pathlib import Path

import numpy as np

from fraud import dataset, metrics, models

ROOT = Path(__file__).resolve().parent.parent


def main():
    pq = ROOT / "data/paysim.parquet"
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    rows = [
        ("no model (allow all)", np.zeros(len(val.y))),
        ("PaySim flag rule", val.flagged.astype(float)),
        ("logistic regression", models.logistic(train.X, train.y).predict_proba(val.X)[:, 1]),
    ]
    print(f"validation: {len(val.y):,} rows, {int(val.y.sum()):,} fraud ({val.y.mean():.2%})")
    print("| model | val PR-AUC | recall at 0.5 | precision at 0.5 | flagged at 0.5 |")
    print("|---|---|---|---|---|")
    for name, score in rows:
        r = metrics.at_threshold(val.y, score, val.amount, 0.5)
        print(f"| {name} | {metrics.pr_auc(val.y, score):.4f} | {r['recall']:.3f} | "
              f"{r['precision']:.3f} | {r['flagged']:,} |")


if __name__ == "__main__":
    main()
