import numpy as np

from fraud import data, pipeline


def test_build_and_decide(paysim_csv, tmp_path):
    pq = tmp_path / "p.parquet"
    data.prepare(paysim_csv, pq)
    from fraud import models
    # Small synthetic data needs smaller leaves than the real settings.
    models.LGBM_PARAMS["min_child_samples"], old = 5, models.LGBM_PARAMS["min_child_samples"]
    try:
        m = pipeline.build(pq)
    finally:
        models.LGBM_PARAMS["min_child_samples"] = old
    assert m.review_raw <= m.block_raw
    from fraud import dataset
    test = dataset.load(pq, "test")
    d = m.decide(test.X)
    assert set(d) <= {"allow", "review", "block"}
    p = m.probability(test.X)
    assert np.all((p >= 0) & (p <= 1))
    # Synthetic fraud is easy: most of it is stopped.
    assert (d[test.y == 1] != "allow").mean() > 0.8
