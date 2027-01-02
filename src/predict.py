"""Use the saved voting model: predictions and SHAP values.

Both are in log yield. The ensemble prediction is the plain average of its
two models, so its SHAP values are the average of theirs as well.
"""
import pickle

import numpy as np
from catboost import Pool

from features import CATEGORICAL, ROOT

MODEL_PATH = ROOT / "models" / "model.pkl"


def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(bundle, df):
    """Return predicted yield in t/ha."""
    X = df[bundle["features"]]
    return np.exp(np.mean([m.predict(X) for m in bundle["models"].values()], axis=0))


def shap_values(bundle, df):
    """Return (values, base): one row per prediction, one column per feature.

    Uses the exact TreeSHAP built into LightGBM and CatBoost.
    base + sum of a row's values = that row's predicted log yield.
    """
    X = df[bundle["features"]]
    parts = []
    for name, model in bundle["models"].items():
        if name == "lightgbm":
            parts.append(model.predict(X, pred_contrib=True))
        else:
            cats = [c for c in CATEGORICAL if c in X.columns]
            parts.append(model.get_feature_importance(Pool(X, cat_features=cats), type="ShapValues"))
    mean = np.mean(parts, axis=0)
    return mean[:, :-1], float(mean[0, -1])
