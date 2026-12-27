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


def cost_curve(y, score, amount, review_cost: float):
    """Expected cost at every distinct threshold, in one pass (sorted, cumulative sums).

    Returns (thresholds, costs): stopping everything with score >= thresholds[i] costs costs[i].
    The last entry is "stop nothing" (threshold +inf).
    """
    y, score, amount = np.asarray(y), np.asarray(score, dtype=np.float64), np.asarray(amount)
    order = np.argsort(-score, kind="stable")
    s, fraud_amt = score[order], np.where(y[order] == 1, amount[order], 0.0)
    caught = np.cumsum(fraud_amt)
    flagged = np.arange(1, len(s) + 1)
    last = np.r_[s[1:] != s[:-1], True]      # cut only between different scores
    thresholds = np.r_[s[last], np.inf]
    costs = np.r_[caught[-1] - caught[last] + review_cost * flagged[last], caught[-1]]
    return thresholds, costs


def best_threshold(y, score, amount, review_cost: float) -> tuple[float, float]:
    """The lowest-cost threshold, placed in the middle of the gap it can move across.

    Any threshold between a cut's score and the next lower distinct score flags the same
    transfers at the same cost. Taking the midpoint (maximum margin) instead of the edge keeps
    the threshold away from the scores it was fitted on, which matters when the next window's
    scores shift.
    """
    thresholds, costs = cost_curve(y, score, amount, review_cost)
    i = int(np.flatnonzero(costs == costs.min()).max())
    if i + 1 >= len(thresholds) - 1:  # the cut is the lowest score, or "stop nothing"
        return float(thresholds[i]), float(costs[i])
    return float((thresholds[i] + thresholds[i + 1]) / 2), float(costs[i])
