"""Why a transfer scored high: TreeSHAP contributions turned into short sentences.

LightGBM's pred_contrib gives, per transfer, each feature's contribution to the raw score
(log-odds) plus a bias, summing exactly to the raw score. The reasons are the features that
pushed the score up most. The Rust scorer computes the same contributions (scorer/src/shap.rs)
and uses the same texts, exported in the model bundle.
"""
import numpy as np

from fraud import features

TEXT = {
    "is_transfer": "transfer type",
    "amount": "amount",
    "payer_balance": "payer's balance before the transfer",
    "payee_balance": "payee's balance before the transfer",
    "amount_share": "takes a large share of the payer's balance",
    "empties_payer": "empties the payer's account",
    "payee_empty": "payee's account is empty",
    "hour": "time of day",
}
assert set(TEXT) == set(features.DEPLOYABLE)


def contributions(booster, X) -> np.ndarray:
    """(rows, features + 1): per-feature contributions, then the bias, in log-odds."""
    return booster.predict(X, pred_contrib=True)


def top(contrib_row, names=features.DEPLOYABLE, k: int = 3) -> list[str]:
    """Texts of the k largest positive contributions, largest first (ties by feature order)."""
    c = np.asarray(contrib_row[:len(names)])
    order = sorted(range(len(names)), key=lambda i: (-c[i], i))
    return [TEXT[names[i]] for i in order[:k] if c[i] > 0]
