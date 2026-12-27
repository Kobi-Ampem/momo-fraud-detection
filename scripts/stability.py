"""Experiment 3a: LightGBM stability. With no regularisation, leaf values explode, scores
saturate at exactly 1.0 and the ranking among saturated rows comes down to tie order.

For each setting: train on the training window in 3 row orders, 400 rounds, and report the
validation PR-AUC (scikit-learn) at several round counts as mean and spread across orders, the
largest leaf value, and the share of validation scores that are exactly 1.0.
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np

from fraud import dataset, features, metrics, models

ROOT = Path(__file__).resolve().parent.parent
SETTINGS = {
    "defaults (lambda_l2 0, min hessian 0.001)": {},
    "lambda_l2 1": {"lambda_l2": 1.0},
    "lambda_l2 10": {"lambda_l2": 10.0},
    "min hessian 1": {"min_sum_hessian_in_leaf": 1.0},
    "lambda_l2 10, min hessian 1": {"lambda_l2": 10.0, "min_sum_hessian_in_leaf": 1.0},
    "max_delta_step 2": {"max_delta_step": 2.0},
}
ROUNDS = (50, 100, 200, 400)


def main():
    pq = ROOT / "data/paysim.parquet"
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    print("| setting | " + " | ".join(f"val PR-AUC at {r}" for r in ROUNDS) +
          " | largest leaf | val scores = 1.0 |")
    print("|---|" + "---|" * (len(ROUNDS) + 2))
    for name, extra in SETTINGS.items():
        ap = {r: [] for r in ROUNDS}
        leaves, ones = [], []
        for order in range(3):
            perm = np.random.default_rng(order).permutation(len(train.y)) if order else slice(None)
            b = lgb.train(dict(models.LGBM_PARAMS, **extra),
                          lgb.Dataset(train.X[perm], train.y[perm], feature_name=features.DEPLOYABLE),
                          num_boost_round=max(ROUNDS))
            for r in ROUNDS:
                ap[r].append(metrics.pr_auc(val.y, b.predict(val.X, num_iteration=r)))
            leaves.append(models.max_leaf(b))
            ones.append((b.predict(val.X) == 1.0).mean())
        cells = [f"{np.mean(v):.4f} (spread {np.ptp(v):.4f})" for v in ap.values()]
        print(f"| {name} | " + " | ".join(cells) + f" | {max(leaves):,.0f} | {np.mean(ones):.2%} |",
              flush=True)


if __name__ == "__main__":
    main()
