import numpy as np

from fraud import drift


def test_psi_zero_for_same_distribution_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=100_000)
    assert drift.psi(ref, rng.normal(size=100_000)) < 0.002
    small, big = drift.psi(ref, rng.normal(0.2, 1, 100_000)), drift.psi(ref, rng.normal(1, 1, 100_000))
    assert 0.02 < small < big


def test_psi_handles_flags_and_empty_bins():
    ref = np.r_[np.zeros(900), np.ones(100)]          # a 0/1 feature: the 0s and the 1s apart
    assert np.allclose(drift.shares(ref, drift.bin_edges(ref)), [drift.EPS, 0.9, 0.1])
    assert drift.psi(ref, ref) == 0
    assert drift.psi(ref, np.ones(1000)) > 1          # everything moved to one bin: finite, large
    assert np.isfinite(drift.psi(ref, np.ones(1000)))


def test_psi_matches_the_formula():
    ref = np.arange(10.0)                              # deciles: one value per bin
    cur = np.r_[np.zeros(5), np.full(5, 9.0)]          # half in the first bin, half in the last
    e = np.full(10, 0.1)
    a = np.maximum(np.r_[0.5, np.zeros(8), 0.5], drift.EPS)
    assert np.isclose(drift.psi(ref, cur), np.sum((a - e) * np.log(a / e)))
