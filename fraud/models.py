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
    # Without an L2 penalty, near-pure fraud leaves get values in the millions (the gradient
    # sum is divided by a tiny hessian sum), scores saturate at exactly 1.0, and the ranking
    # among them is decided by tie order. Experiment 3a: 10 is stable (largest leaf 6).
    "lambda_l2": 10.0,
    "verbose": -1,
    "seed": 0,
    "deterministic": True,
    "num_threads": 4,
}

# Validation PR-AUC is flat from 50 to 400 rounds once regularised (experiment 3a), so a fixed
# count replaces early stopping on LightGBM's average precision, which chased noisy peaks.
ROUNDS = 200


def lgbm(X, y, names, params=None, weight=None, rounds: int = ROUNDS):
    import lightgbm as lgb

    p = dict(LGBM_PARAMS, **(params or {}))
    return lgb.train(p, lgb.Dataset(X, y, weight=weight, feature_name=names), num_boost_round=rounds)


def max_leaf(booster) -> float:
    """The largest absolute leaf value in a LightGBM model."""
    best = 0.0
    for tree in booster.dump_model()["tree_info"]:
        stack = [tree["tree_structure"]]
        while stack:
            n = stack.pop()
            if "leaf_value" in n:
                best = max(best, abs(n["leaf_value"]))
            else:
                stack += [n["left_child"], n["right_child"]]
    return best
