import numpy as np
import pytest

from fraud import dataset, data, features, metrics


def test_at_threshold_and_cost():
    y = np.array([1, 1, 0, 0, 0])
    score = np.array([0.9, 0.2, 0.8, 0.1, 0.0])
    amount = np.array([1000.0, 500.0, 10.0, 10.0, 10.0])
    r = metrics.at_threshold(y, score, amount, 0.5)
    assert (r["flagged"], r["recall"], r["precision"], r["false_alarms"]) == (2, 0.5, 0.5, 1)
    assert r["money_caught"] == pytest.approx(1000 / 1500)
    # Stop two (review cost 20 each), miss the 500.
    assert metrics.expected_cost(y, score, amount, 0.5, 20) == 540
    # Stopping everything costs 5 reviews; stopping nothing costs all the fraud.
    assert metrics.expected_cost(y, score, amount, 0.0, 20) == 100
    assert metrics.expected_cost(y, score, amount, 1.1, 20) == 1500
    t, cost = metrics.best_threshold(y, score, amount, 20)
    # Stop the three highest (0.2 and up): catches both frauds. Any cut in (0.1, 0.2] does
    # the same, so the threshold is the middle of that gap.
    assert (t, cost) == (pytest.approx(0.15), 60)
    thresholds, costs = metrics.cost_curve(y, score, amount, 20)
    for t, c in zip(thresholds, costs):  # the fast curve agrees with the direct formula
        assert c == metrics.expected_cost(y, score, amount, t, 20)


def test_pr_auc_rewards_ranking_fraud_first():
    y = np.array([0, 0, 0, 1])
    assert metrics.pr_auc(y, [0.1, 0.2, 0.3, 0.9]) == 1.0
    assert metrics.pr_auc(y, [0.9, 0.2, 0.3, 0.1]) == pytest.approx(0.25)


def test_load_parts(paysim_csv, tmp_path):
    pq = tmp_path / "p.parquet"
    data.prepare(paysim_csv, pq)
    train = dataset.load(pq, "train")
    assert train.X.shape[1] == len(features.DEPLOYABLE)
    assert len(train.y) == len(train.amount) == len(train.step) == train.X.shape[0]
    assert train.step.max() <= 400 and np.all(np.diff(train.step) >= 0)
    wide = dataset.load(pq, "test", features.AFTER_BALANCE)
    assert wide.X.shape[1] == len(features.AFTER_BALANCE)
