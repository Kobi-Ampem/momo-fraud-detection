import numpy as np

from fraud import data, dataset, features, models, reasons


def test_contributions_sum_to_raw_score(paysim_csv, tmp_path):
    pq = tmp_path / "p.parquet"
    data.prepare(paysim_csv, pq)
    train, test = dataset.load(pq, "train"), dataset.load(pq, "test")
    b = models.lgbm(train.X, train.y, features.DEPLOYABLE, params={"min_child_samples": 5}, rounds=50)
    c = reasons.contributions(b, test.X)
    assert c.shape == (len(test.y), len(features.DEPLOYABLE) + 1)
    assert np.allclose(c.sum(axis=1), b.predict(test.X, raw_score=True))


def test_top_keeps_only_positive_in_order():
    row = np.array([0.0, 2.0, -1.0, 0.5, 3.0, 0.5, -0.2, 0.1, -4.0])  # last: bias
    assert reasons.top(row) == ["takes a large share of the payer's balance", "amount",
                                "payee's balance before the transfer"]
    assert reasons.top(-np.abs(row)) == []
