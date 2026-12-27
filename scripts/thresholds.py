"""Experiment 4: review and block thresholds on LightGBM's raw score, on the validation window.

Sweeps the assumed review cost and the block precision target on all of validation, then checks
stability: thresholds chosen on one half of validation, applied to the other half.
"""
from pathlib import Path

import numpy as np

from fraud import dataset, features, metrics, models, policy

ROOT = Path(__file__).resolve().parent.parent


def days(step) -> float:
    return (step.max() - step.min() + 1) / 24


def main():
    pq = ROOT / "data/paysim.parquet"
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    raw = models.lgbm(train.X, train.y, features.DEPLOYABLE).predict(val.X, raw_score=True)
    y, amount, d = val.y, val.amount, days(val.step)
    fraud_money = amount[y == 1].sum()
    print(f"validation: {len(y):,} transfers over {d:.2f} days, {int(y.sum()):,} fraud worth "
          f"{fraud_money:,.0f}; frauds with amount 0: {int(((y == 1) & (amount == 0)).sum())}")
    print(f"lowest raw score of a fraud with amount > 0: {raw[(y == 1) & (amount > 0)].min():.2f}; "
          f"highest raw score of an honest transfer: {raw[y == 0].max():.2f}")

    print("\n| review cost | review threshold (raw) | stopped per day (review or block) | recall | money caught | honest stopped per day |")
    print("|---|---|---|---|---|---|")
    for cost in (1, 5, 20, 50, 200, 1000):
        t = policy.review_threshold(y, raw, amount, cost)
        r = metrics.at_threshold(y, raw, amount, t)
        print(f"| {cost} | {t:.2f} | {r['flagged'] / d:.0f} | {r['recall']:.4f} | "
              f"{r['money_caught']:.4%} | {r['false_alarms'] / d:.1f} |")

    review = policy.review_threshold(y, raw, amount)
    print(f"\n(blocking starts at or above the review threshold, {review:.2f})")
    print("| block precision target | block threshold (raw) | blocked per day | precision | recall | honest blocked |")
    print("|---|---|---|---|---|---|")
    for target in (0.9, 0.95, 0.99, 0.999):
        t = policy.block_threshold(y, raw, target, floor=review)
        r = metrics.at_threshold(y, raw, amount, t)
        print(f"| {target} | {t:.2f} | {r['flagged'] / d:.0f} | {r['precision']:.4f} | "
              f"{r['recall']:.4f} | {r['false_alarms']} |")

    print("\nStability (review cost 20, block precision 0.999): chosen on one half, applied to the other")
    print("| chosen on | review | block | other half: recall | money caught | stopped per day | honest blocked |")
    print("|---|---|---|---|---|---|---|")
    halves = {"steps 401-475": val.step <= 475, "steps 476-550": val.step > 475}
    for name, m in halves.items():
        rt = policy.review_threshold(y[m], raw[m], amount[m], 20)
        bt = policy.block_threshold(y[m], raw[m], 0.999, floor=rt)
        o = ~m
        r = metrics.at_threshold(y[o], raw[o], amount[o], rt)
        blocked_honest = int(((raw[o] >= bt) & (y[o] == 0)).sum())
        print(f"| {name} | {rt:.2f} | {bt:.2f} | {r['recall']:.4f} | {r['money_caught']:.4%} | "
              f"{r['flagged'] / days(val.step[o]):.0f} | {blocked_honest} |")


if __name__ == "__main__":
    main()
