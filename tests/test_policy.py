import numpy as np
import pytest

from fraud import policy


def test_thresholds():
    y = np.array([0, 0, 0, 1, 0, 1, 1])
    p = np.array([0.0, 0.1, 0.2, 0.2, 0.6, 0.9, 0.95])
    amount = np.array([10, 10, 10, 1000, 10, 1000, 1000.0])
    # Reviewing from 0.2 up catches all fraud for 4 reviews (80); from 0.6, misses 1000.
    assert policy.review_threshold(y, p, amount, review_cost=20) == pytest.approx(0.15)
    # With very expensive reviews, it is cheaper to review only 0.9 and up (gap 0.6 to 0.9).
    assert policy.review_threshold(y, p, amount, review_cost=900) == pytest.approx(0.75)
    assert policy.block_threshold(y, p, 0.99) == 0.9
    assert policy.block_threshold(y, p, 0.6) == 0.2   # 0.2 and up: 3 of 5 are fraud
    assert policy.block_threshold(np.zeros(3), np.ones(3), 0.99) == float("inf")
    # The floor keeps blocking above reviewing.
    assert policy.block_threshold(y, p, 0.6, floor=0.5) == 0.6


def test_decide():
    assert [policy.decide(p, 0.1, 0.9) for p in (0.05, 0.1, 0.5, 0.9, 1.0)] == \
        ["allow", "review", "review", "block", "block"]
