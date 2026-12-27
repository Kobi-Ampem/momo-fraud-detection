"""Experiment 2: how much of PaySim's accuracy is the after-balance leak, and the hour.

Trains logistic regression and LightGBM on three feature sets and scores validation. Then the
after-balance model is shown validation rows the way ledgr would describe them: "after" is
always before minus amount (so both balance errors are zero).
"""
from pathlib import Path

import numpy as np

from fraud import dataset, features, metrics, models

ROOT = Path(__file__).resolve().parent.parent


def ledgr_view(X: np.ndarray) -> np.ndarray:
    """After-balance features rewritten as ledgr computes them."""
    X = X.copy()
    i = {n: k for k, n in enumerate(features.AFTER_BALANCE)}
    X[:, i["payer_after"]] = X[:, i["payer_balance"]] - X[:, i["amount"]]
    X[:, i["payee_after"]] = X[:, i["payee_balance"]] + X[:, i["amount"]]
    X[:, i["payer_error"]] = 0.0
    X[:, i["payee_error"]] = 0.0
    return X


def main():
    pq = ROOT / "data/paysim.parquet"
    train = dataset.load(pq, "train", features.AFTER_BALANCE)
    val = dataset.load(pq, "val", features.AFTER_BALANCE)
    no_hour = [n for n in features.DEPLOYABLE if n != "hour"]
    sets = {
        "with after-balances": features.AFTER_BALANCE,
        "deployable": features.DEPLOYABLE,
        "deployable without hour": no_hour,
    }
    print("| features | logistic val PR-AUC | LightGBM val PR-AUC | LightGBM best iteration |")
    print("|---|---|---|---|")
    boosters = {}
    for name, cols in sets.items():
        idx = [features.AFTER_BALANCE.index(c) for c in cols]
        lr = models.logistic(train.X[:, idx], train.y).predict_proba(val.X[:, idx])[:, 1]
        b = models.lgbm(train.X[:, idx], train.y, val.X[:, idx], val.y, cols)
        boosters[name] = b
        print(f"| {name} | {metrics.pr_auc(val.y, lr):.4f} | "
              f"{metrics.pr_auc(val.y, b.predict(val.X[:, idx])):.4f} | {b.best_iteration} |")

    b = boosters["with after-balances"]
    paysim, ledgr = b.predict(val.X), b.predict(ledgr_view(val.X))
    print("\nThe after-balance LightGBM on validation, as PaySim records it and as ledgr would:")
    print("| input | PR-AUC | share of honest transfers scored >= 0.5 | recall at 0.5 |")
    print("|---|---|---|---|")
    for name, s in (("PaySim's after-balances", paysim), ("ledgr's after = before - amount", ledgr)):
        r = metrics.at_threshold(val.y, s, val.amount, 0.5)
        print(f"| {name} | {metrics.pr_auc(val.y, s):.4f} | "
              f"{(s[val.y == 0] >= 0.5).mean():.2%} | {r['recall']:.3f} |")


if __name__ == "__main__":
    main()
