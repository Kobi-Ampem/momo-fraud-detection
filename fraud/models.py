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
