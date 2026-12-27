"""Experiment 1b: LightGBM on the deployable features, early-stopped on validation PR-AUC."""
import time
from pathlib import Path

from fraud import dataset, features, metrics, models

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments/out"


def main():
    pq = ROOT / "data/paysim.parquet"
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    start = time.time()
    booster = models.lgbm(train.X, train.y, val.X, val.y, features.DEPLOYABLE)
    took = time.time() - start
    score = booster.predict(val.X)
    OUT.mkdir(parents=True, exist_ok=True)
    booster.save_model(OUT / "lgbm_deployable.txt")
    gain = dict(zip(features.DEPLOYABLE, booster.feature_importance("gain")))
    print(f"trained in {took:.0f} s, best iteration {booster.best_iteration}, "
          f"val PR-AUC {metrics.pr_auc(val.y, score):.4f}")
    total = sum(gain.values())
    print("gain share:", ", ".join(f"{k} {v / total:.1%}" for k, v in
                                   sorted(gain.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
