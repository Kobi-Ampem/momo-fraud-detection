"""Turning a score into allow, review or block (experiment 4).

Thresholds are set on LightGBM's raw score (log-odds), which keeps the model's full ranking;
the isotonic calibration has only a few levels and is used for the probability reported to
ledgr, not for deciding.

review: the threshold with the lowest expected cost, where a missed fraud costs its amount and
        every review costs REVIEW_COST (an analyst's time, an assumption).
block:  from the lowest score at or above the review threshold where precision reaches
        BLOCK_PRECISION: blocking an honest customer is worse than reviewing one, so blocking
        needs near certainty. Between the two, a person decides.
"""
import numpy as np

from fraud import metrics

REVIEW_COST = 20.0        # GHS per review, assumed: about 10 minutes of an analyst's time
BLOCK_PRECISION = 0.999


def review_threshold(y, score, amount, review_cost: float = REVIEW_COST) -> float:
    t, _ = metrics.best_threshold(y, score, amount, review_cost)
    return t


def block_threshold(y, score, precision: float = BLOCK_PRECISION, floor: float = -np.inf) -> float:
    """The lowest threshold, among the distinct scores at or above floor, from which the
    precision reaches the target; +inf (never block) if none does. Pass the review threshold
    as floor so the block band sits above the review band."""
    y, score = np.asarray(y), np.asarray(score, dtype=np.float64)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    prec = np.cumsum(y[order]) / np.arange(1, len(s) + 1)
    last = np.r_[s[1:] != s[:-1], True]
    ok = np.flatnonzero(last & (prec >= precision) & (s >= floor))
    return float(s[ok.max()]) if len(ok) else float("inf")


def decide(p: float, review: float, block: float) -> str:
    if p >= block:
        return "block"
    if p >= review:
        return "review"
    return "allow"
