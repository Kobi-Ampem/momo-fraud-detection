import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from fraud import calibration


def test_matches_sklearn_and_is_monotone():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-2 * raw))).astype(int)
    xs, ys = calibration.fit(raw, y)
    assert np.all(np.diff(xs) > 0) and np.all(np.diff(ys) >= 0)
    probe = np.linspace(-6, 6, 1001)  # includes values outside the fitted range: clipped
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
    assert np.allclose(calibration.apply(xs, ys, probe), iso.predict(probe))


def test_ece():
    y = np.array([0, 0, 1, 1])
    assert calibration.expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0
    assert calibration.expected_calibration_error(y, np.array([0.5] * 4)) == 0
    assert calibration.expected_calibration_error(y, np.array([0.95, 0.95, 0.95, 0.95])) == pytest.approx(0.45)
