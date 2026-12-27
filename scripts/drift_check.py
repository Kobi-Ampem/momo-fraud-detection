"""Experiment 6: drift alerts. PSI of each feature and of the model's raw score, per 50-step
window, against a reference (training steps 1 to 200).

- null: windows inside the training period (201 to 400), where nothing changed on purpose;
- real: validation and test windows, where the fraud rate rises;
- simulated: window 351-400 with amounts inflated, or the clock shifted.
The alert statistic is the largest PSI across features and the score; the alert level is swept.
"""
from pathlib import Path

import numpy as np

from fraud import data, dataset, drift, features, pipeline

ROOT = Path(__file__).resolve().parent.parent
NAMES = features.DEPLOYABLE + ["raw score"]


def rows(part, lo, hi, m):
    k = (part.step >= lo) & (part.step <= hi)
    return np.column_stack([part.X[k], m.raw(part.X[k])]), part.y[k]


def recompute(X, amount_factor=1.0, hour_shift=0):
    """Rebuild the deployable features after changing amounts or the clock."""
    t = np.where(X[:, 0] == 1, "TRANSFER", "CASH_OUT")
    return features.deployable(t, X[:, 1] * amount_factor, X[:, 2], X[:, 3], (X[:, 7] + hour_shift) % 24)


def main():
    pq = ROOT / "data/paysim.parquet"
    m = pipeline.build(pq)
    split = data.Split(train=(1, 400))
    train = dataset.load(pq, "train", split=split)
    val, test = dataset.load(pq, "val"), dataset.load(pq, "test")
    ref, _ = rows(train, 1, 200, m)
    windows = {}
    for lo in range(201, 401, 50):
        windows[f"null {lo}-{lo + 49}"] = rows(train, lo, lo + 49, m)[0]
    for part, (a, b) in ((val, (401, 550)), (test, (551, 743))):
        for lo in range(a, b + 1, 50):
            hi = min(lo + 49, b)
            windows[f"real {lo}-{hi}"] = rows(part, lo, hi, m)[0]
    base, _ = rows(train, 351, 400, m)
    for f in (1.05, 1.1, 1.25, 1.5):
        X = recompute(base[:, :-1], amount_factor=f)
        windows[f"sim amounts x{f}"] = np.column_stack([X, m.raw(X)])
    for h in (1, 3):
        X = recompute(base[:, :-1], hour_shift=h)
        windows[f"sim clock +{h} h"] = np.column_stack([X, m.raw(X)])

    print("| window | rows | " + " | ".join(NAMES) + " | max |")
    print("|---|---|" + "---|" * (len(NAMES) + 1))
    stats = {}
    for name, W in windows.items():
        p = [drift.psi(ref[:, i], W[:, i]) for i in range(len(NAMES))]
        stats[name] = max(p)
        print(f"| {name} | {len(W):,} | " + " | ".join(f"{v:.3f}" for v in p) + f" | {max(p):.3f} |")

    print("\n| alert level | null windows alerting (false alarms) | real windows alerting | simulated shifts caught |")
    print("|---|---|---|---|")
    for level in (0.05, 0.1, 0.2, 0.25, 0.5):
        cnt = {k: (sum(v > level for n, v in stats.items() if n.startswith(k)),
                   sum(n.startswith(k) for n in stats)) for k in ("null", "real", "sim")}
        print(f"| {level} | " + " | ".join(f"{a} of {b}" for a, b in cnt.values()) + " |")


if __name__ == "__main__":
    main()
