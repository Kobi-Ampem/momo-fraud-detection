"""Isotonic calibration from LightGBM's raw score (log-odds) to a probability.

Fitted on held-out data. Stored as the breakpoints of a monotone piecewise-linear function, so
the Rust scorer reproduces it with a binary search and one interpolation (np.interp semantics:
clipped at both ends).
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression


def fit(raw, y) -> tuple[np.ndarray, np.ndarray]:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, y)
    return iso.X_thresholds_.astype(np.float64), iso.y_thresholds_.astype(np.float64)


def apply(xs: np.ndarray, ys: np.ndarray, raw) -> np.ndarray:
    return np.interp(raw, xs, ys)


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Average gap between predicted and observed fraud rate, weighted by rows per bin
    (equal-width bins on the predicted probability)."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    gap = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            gap += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(gap)
