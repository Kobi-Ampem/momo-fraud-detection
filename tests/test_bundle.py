"""Checks on the committed model: they need no data, only model/bundle.json and parity.json."""
import json
from pathlib import Path

import numpy as np
import pytest

from fraud import bundle, calibration, data, dataset, features, models, reasons

MODEL = Path(__file__).resolve().parent.parent / "model"


@pytest.fixture(scope="module")
def b():
    return bundle.load(MODEL / "bundle.json")


@pytest.fixture(scope="module")
def cases():
    return json.loads((MODEL / "parity.json").read_text())["cases"]


def test_leaves_stay_small(b):
    """Regression guard for experiment 3a: unregularised training made leaves in the millions."""
    assert bundle.max_leaf(b) < 50


def test_bundle_shape(b):
    assert b["features"] == features.DEPLOYABLE
    assert b["thresholds"]["review_raw"] <= b["thresholds"]["block_raw"]
    assert set(b["reasons"]) == set(features.DEPLOYABLE)
    assert np.all(np.diff(b["calibration"]["x"]) > 0)


def test_python_tree_walk_matches_lightgbm(b, cases):
    for c in cases:
        assert features.from_event(c["event"]).tolist() == c["features"]
        assert bundle.raw_score(b, c["features"]) == pytest.approx(c["raw"], abs=1e-9)
        assert sum(c["contributions"]) + c["bias"] == pytest.approx(c["raw"], abs=1e-9)


def test_probability_decision_and_reasons(b, cases):
    t = b["thresholds"]
    for c in cases:
        p = calibration.apply(np.array(b["calibration"]["x"]), np.array(b["calibration"]["y"]), c["raw"])
        assert p == pytest.approx(c["probability"], abs=1e-12)
        want = "block" if c["raw"] >= t["block_raw"] else "review" if c["raw"] >= t["review_raw"] else "allow"
        assert c["decision"] == want
        assert c["reasons"] == reasons.top(np.r_[c["contributions"], c["bias"]])


def test_flatten_matches_booster(paysim_csv, tmp_path):
    pq = tmp_path / "p.parquet"
    data.prepare(paysim_csv, pq)
    tr, te = dataset.load(pq, "train"), dataset.load(pq, "test")
    booster = models.lgbm(tr.X, tr.y, features.DEPLOYABLE, params={"min_child_samples": 5}, rounds=30)
    flat = {"trees": [bundle.flatten(t["tree_structure"]) for t in booster.dump_model()["tree_info"]]}
    want = booster.predict(te.X, raw_score=True)
    got = [bundle.raw_score(flat, x) for x in te.X]
    assert np.allclose(got, want, atol=1e-9)
