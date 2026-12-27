"""The served model, built the same way every time: LightGBM on the training window, isotonic
calibration and both thresholds from the validation window. The test window is never used."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fraud import calibration, dataset, features, models, policy


@dataclass
class Model:
    booster: object
    calib_x: np.ndarray
    calib_y: np.ndarray
    review_raw: float
    block_raw: float

    def raw(self, X) -> np.ndarray:
        return self.booster.predict(X, raw_score=True)

    def probability(self, X) -> np.ndarray:
        return calibration.apply(self.calib_x, self.calib_y, self.raw(X))

    def decide(self, X) -> np.ndarray:
        raw = self.raw(X)
        return np.where(raw >= self.block_raw, "block",
                        np.where(raw >= self.review_raw, "review", "allow"))


def build(parquet: Path, con=None) -> Model:
    train = dataset.load(parquet, "train", con=con)
    val = dataset.load(parquet, "val", con=con)
    booster = models.lgbm(train.X, train.y, features.DEPLOYABLE)
    raw = booster.predict(val.X, raw_score=True)
    xs, ys = calibration.fit(raw, val.y)
    review = policy.review_threshold(val.y, raw, val.amount)
    block = policy.block_threshold(val.y, raw, floor=review)
    return Model(booster, xs, ys, review, block)
