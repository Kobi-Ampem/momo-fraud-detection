"""Models: a logistic regression baseline and LightGBM."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def signed_log(x):
    """log1p that keeps the sign: amounts and balances span 0 to tens of millions."""
    return np.sign(x) * np.log1p(np.abs(x))


def logistic(X, y, class_weight="balanced", seed: int = 0):
    model = make_pipeline(FunctionTransformer(signed_log), StandardScaler(),
                          LogisticRegression(class_weight=class_weight, max_iter=2000,
                                             random_state=seed))
    return model.fit(X, y)


LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,  # a leaf needs 100 rows: fraud is rare, small leaves overfit it
    "verbose": -1,
    "seed": 0,
    "deterministic": True,
    "num_threads": 4,
}


def lgbm(X, y, X_val, y_val, names, params=None, weight=None, rounds: int = 2000,
         patience: int = 100):
    """LightGBM with early stopping on validation average precision (PR-AUC)."""
    import lightgbm as lgb

    p = dict(LGBM_PARAMS, metric="average_precision", **(params or {}))
    train = lgb.Dataset(X, y, weight=weight, feature_name=names, free_raw_data=True)
    val = lgb.Dataset(X_val, y_val, reference=train)
    return lgb.train(p, train, num_boost_round=rounds, valid_sets=[val],
                     callbacks=[lgb.early_stopping(patience, verbose=False)])
