"""Population stability index (PSI): how far a feature's distribution has moved.

PSI = sum over bins of (a - e) * ln(a / e), where e and a are the shares of the reference and
the new data in each bin. Bins are deciles of the reference, so each holds about 10% of it.
0 means no change; the folklore says 0.1 is "some" and 0.25 "major" shift, but experiment 6
sets the alert level from this data instead.
"""
import numpy as np

EPS = 1e-4  # an empty bin would make ln(a / e) infinite


def bin_edges(reference, bins: int = 10) -> np.ndarray:
    """Inner edges at the reference's quantiles; repeated values (a feature that is mostly 0,
    or a 0/1 flag) collapse into fewer bins."""
    return np.unique(np.quantile(np.asarray(reference, dtype=np.float64), np.linspace(0, 1, bins + 1)[1:-1]))


def shares(x, edges) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
    return np.maximum(counts / max(1, len(x)), EPS)


def psi(reference, current, bins: int = 10) -> float:
    edges = bin_edges(reference, bins)
    e, a = shares(reference, edges), shares(current, edges)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(X_ref, X_cur, names) -> dict[str, float]:
    return {n: psi(X_ref[:, i], X_cur[:, i]) for i, n in enumerate(names)}
