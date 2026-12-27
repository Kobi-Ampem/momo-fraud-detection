"""Metrics for rare fraud: precision-recall, not accuracy.

With 0.2% fraud, "never fraud" is 99.8% accurate and catches nothing, and ROC-AUC looks good
for weak models because true negatives are plentiful. PR-AUC (average precision) only rewards
finding fraud without flagging honest transfers.
"""
import numpy as np
from sklearn.metrics import average_precision_score


def pr_auc(y, score) -> float:
    return float(average_precision_score(y, score))


def at_threshold(y, score, amount, threshold: float) -> dict:
    """What happens if everything with score >= threshold is stopped."""
    y, score, amount = np.asarray(y), np.asarray(score), np.asarray(amount)
    flag = score >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fraud_money = float(amount[y == 1].sum())
    return {
        "threshold": threshold,
        "flagged": int(flag.sum()),
        "recall": tp / max(1, int((y == 1).sum())),
        "precision": tp / max(1, tp + fp),
        "false_alarms": fp,
        "money_caught": float(amount[flag & (y == 1)].sum()) / fraud_money if fraud_money else 0.0,
    }


def expected_cost(y, score, amount, threshold: float, review_cost: float) -> float:
    """Missed fraud costs its amount; every stopped transfer costs one analyst review."""
    y, score, amount = np.asarray(y), np.asarray(score), np.asarray(amount)
    flag = score >= threshold
    return float(amount[(~flag) & (y == 1)].sum() + review_cost * flag.sum())


def best_threshold(y, score, amount, review_cost: float, candidates=None) -> tuple[float, float]:
    """The threshold with the lowest expected cost, among the distinct scores (or candidates)."""
    if candidates is None:
        candidates = np.unique(np.quantile(score, np.linspace(0, 1, 2001)))
    costs = [expected_cost(y, score, amount, t, review_cost) for t in candidates]
    i = int(np.argmin(costs))
    return float(candidates[i]), float(costs[i])
