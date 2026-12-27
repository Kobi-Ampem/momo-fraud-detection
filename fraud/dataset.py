"""Feature matrices and labels for each part of the time split."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fraud import data, features


@dataclass
class Part:
    X: np.ndarray        # features
    y: np.ndarray        # 1 for fraud
    amount: np.ndarray   # for money-weighted metrics
    step: np.ndarray     # for drift by time window
    flagged: np.ndarray  # PaySim's own isFlaggedFraud rule


def load(parquet: Path, which: str, names: list[str] = features.DEPLOYABLE,
         split: data.Split = data.Split(), con=None) -> Part:
    con = con or data.connect()
    cols = con.execute(
        f"SELECT {', '.join(features.COLUMNS)}, isFraud, isFlaggedFraud "
        f"FROM ({data.part(parquet, which, split)}) ORDER BY step, nameOrig, nameDest, amount"
    ).fetchnumpy()
    return Part(X=features.from_paysim(cols, names), y=np.asarray(cols["isFraud"], dtype=np.int8),
                amount=np.asarray(cols["amount"]), step=np.asarray(cols["step"]),
                flagged=np.asarray(cols["isFlaggedFraud"], dtype=np.int8))
