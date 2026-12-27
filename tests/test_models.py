from fraud import dataset, data, metrics, models


def test_logistic_learns_synthetic_fraud(paysim_csv, tmp_path):
    pq = tmp_path / "p.parquet"
    data.prepare(paysim_csv, pq)
    train, val = dataset.load(pq, "train"), dataset.load(pq, "val")
    score = models.logistic(train.X, train.y).predict_proba(val.X)[:, 1]
    # Synthetic fraud empties the payer into an empty account: easy to learn.
    assert metrics.pr_auc(val.y, score) > 0.8
