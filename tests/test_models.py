from fraud import dataset, data, metrics, models


def test_logistic_learns_synthetic_fraud(paysim_csv, tmp_path):
    pq = tmp_path / "p.parquet"
    data.prepare(paysim_csv, pq)
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    score = models.logistic(train.X, train.y).predict_proba(val.X)[:, 1]
    # Synthetic fraud empties the payer into an empty account: easy to learn.
    assert metrics.pr_auc(val.y, score) > 0.8


def test_lgbm_learns_synthetic_fraud(paysim_csv, tmp_path):
    pq = tmp_path / "p.parquet"
    data.prepare(paysim_csv, pq)
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    from fraud import features
    booster = models.lgbm(train.X, train.y, val.X, val.y, features.DEPLOYABLE,
                          params={"min_child_samples": 5}, rounds=200, patience=20)
    assert metrics.pr_auc(val.y, booster.predict(val.X)) > 0.8
