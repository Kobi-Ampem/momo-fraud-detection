"""The test window (steps 551 to 743), used once: every model and the served policy."""
from pathlib import Path

import numpy as np

from fraud import calibration, dataset, features, metrics, models, pipeline

ROOT = Path(__file__).resolve().parent.parent


def main():
    pq = ROOT / "data/paysim.parquet"
    m = pipeline.build(pq)
    train, test = dataset.load(pq, "train"), dataset.load(pq, "test")
    d = (test.step.max() - test.step.min() + 1) / 24
    print(f"test: {len(test.y):,} transfers over {d:.1f} days, {int(test.y.sum()):,} fraud "
          f"({test.y.mean():.2%}) worth {test.amount[test.y == 1].sum():,.0f}")
    print(f"served thresholds (raw): review {m.review_raw:.2f}, block {m.block_raw:.2f}")

    wide_tr, wide_te = (dataset.load(pq, w, features.AFTER_BALANCE) for w in ("train", "test"))
    scores = {
        "no model (allow all)": np.zeros(len(test.y)),
        "PaySim flag rule": test.flagged.astype(float),
        "logistic regression": models.logistic(train.X, train.y).predict_proba(test.X)[:, 1],
        "LightGBM, deployable (served)": m.raw(test.X),
        "LightGBM, with after-balances (not servable)":
            models.lgbm(wide_tr.X, wide_tr.y, features.AFTER_BALANCE).predict(wide_te.X),
    }
    print("\n| model | test PR-AUC |")
    print("|---|---|")
    for name, s in scores.items():
        print(f"| {name} | {metrics.pr_auc(test.y, s):.4f} |")

    decision = m.decide(test.X)
    print("\n| decision | transfers | per day | fraud | honest | fraud money |")
    print("|---|---|---|---|---|---|")
    for dname in ("allow", "review", "block"):
        k = decision == dname
        print(f"| {dname} | {int(k.sum()):,} | {k.sum() / d:.0f} | {int(test.y[k].sum()):,} | "
              f"{int((test.y[k] == 0).sum()):,} | {test.amount[k & (test.y == 1)].sum():,.0f} |")
    stopped = decision != "allow"
    caught = test.amount[stopped & (test.y == 1)].sum() / test.amount[test.y == 1].sum()
    print(f"\nrecall {test.y[stopped].sum() / test.y.sum():.4f}, fraud money stopped {caught:.4%}, "
          f"honest customers blocked {int(((decision == 'block') & (test.y == 0)).sum())}")
    p = m.probability(test.X)
    print(f"calibration on test: ECE {calibration.expected_calibration_error(test.y, p):.5f}, "
          f"mean probability {p.mean():.4f} against fraud rate {test.y.mean():.4f}")
    missed = (decision == "allow") & (test.y == 1)
    if missed.any():
        print("\nmissed frauds (raw score, amount, features):")
        for i in np.flatnonzero(missed)[:10]:
            print(f"  {m.raw(test.X[i:i + 1])[0]:.2f}  {test.amount[i]:,.2f}  "
                  f"{dict(zip(features.DEPLOYABLE, np.round(test.X[i], 3)))}")


if __name__ == "__main__":
    main()
