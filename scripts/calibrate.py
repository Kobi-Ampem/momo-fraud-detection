"""Experiment 5: calibration. Fit isotonic on validation steps 401 to 475, check on 476 to 550."""
from pathlib import Path

import numpy as np

from fraud import calibration, dataset, features, models

ROOT = Path(__file__).resolve().parent.parent


def reliability(y, p, edges=(0, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0001)):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            rows.append((lo, min(hi, 1.0), int(m.sum()), float(p[m].mean()), float(y[m].mean())))
    return rows


def main():
    pq = ROOT / "data/paysim.parquet"
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    booster = models.lgbm(train.X, train.y, features.DEPLOYABLE)
    raw = booster.predict(val.X, raw_score=True)
    fit_part, check = val.step <= 475, val.step > 475
    xs, ys = calibration.fit(raw[fit_part], val.y[fit_part])
    p_model = 1 / (1 + np.exp(-raw[check]))
    p_cal = calibration.apply(xs, ys, raw[check])
    y = val.y[check]
    print(f"fit on {fit_part.sum():,} rows ({val.y[fit_part].mean():.2%} fraud), "
          f"checked on {check.sum():,} ({y.mean():.2%} fraud); {len(xs)} breakpoints")
    print("| score | ECE | mean score | observed fraud rate |")
    print("|---|---|---|---|")
    for name, p in (("model probability", p_model), ("isotonic", p_cal)):
        print(f"| {name} | {calibration.expected_calibration_error(y, p):.5f} | {p.mean():.4f} | {y.mean():.4f} |")
    for name, p in (("model probability", p_model), ("isotonic", p_cal)):
        print(f"\n{name}: reliability")
        print("| predicted range | rows | mean predicted | observed |")
        print("|---|---|---|---|")
        for lo, hi, n, pm, om in reliability(y, p):
            print(f"| {lo:g} to {hi:g} | {n:,} | {pm:.4f} | {om:.4f} |")


if __name__ == "__main__":
    main()
