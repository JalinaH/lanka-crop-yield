"""Compare models, tune the best candidates and save the final one.

Time-based evaluation:
  tuning  walk forward, validating on 2021 and then 2022
  test    2023 and 2024, used once at the end
The winner is chosen on the validation years, never on the test years.
Run: python src/train.py
"""
import json
import pickle
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, median_absolute_error, r2_score)
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, FEATURES, HISTORY, ROOT, WEATHER, add_features, load

warnings.filterwarnings("ignore", message="X does not have valid feature names")
SEED = 42
VALID_YEARS, TEST_YEARS = (2021, 2022), (2023, 2024)
N_TRIALS = 25

LGBM_SPACE = {
    "n_estimators": [150, 300, 500], "learning_rate": [0.02, 0.03, 0.05],
    "num_leaves": [7, 15, 31], "min_child_samples": [10, 20, 40],
    "subsample": [0.7, 0.9], "subsample_freq": [1], "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0, 1, 5], "objective": ["mae", "huber"],
}
CAT_SPACE = {
    "iterations": [200, 400, 600], "learning_rate": [0.03, 0.05, 0.08],
    "depth": [4, 5, 6], "l2_leaf_reg": [1, 3, 8], "loss_function": ["MAE", "RMSE"],
}


def fill_gaps(X):
    """Linear regression and random forest cannot take missing history."""
    X = X.copy()
    X["past_median"] = X.past_median.fillna(X.crop_last_year)
    X["yield_last_year"] = X.yield_last_year.fillna(X.past_median)
    X["yield_two_years_ago"] = X.yield_two_years_ago.fillna(X.past_median)
    for col in HISTORY:
        X[col] = np.log(X[col])
    return X


class Model:
    """Trains on log yield, because yields range from under 1 to over 40 t/ha."""

    def __init__(self, kind, features=FEATURES, **params):
        self.kind, self.features, self.params = kind, features, params

    def fit(self, df):
        X, y = df[self.features], np.log(df.yield_t_ha)
        if self.kind == "lightgbm":
            self.est = LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=4, **self.params)
            self.est.fit(X, y)
        elif self.kind == "catboost":
            cats = [c for c in CATEGORICAL if c in self.features]
            self.est = CatBoostRegressor(random_seed=SEED, verbose=0, allow_writing_files=False,
                                         cat_features=cats, **self.params)
            self.est.fit(X, y)
        else:
            numeric = [c for c in self.features if c not in CATEGORICAL]
            prep = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                                           (StandardScaler(), numeric))
            reg = (LinearRegression() if self.kind == "linear" else
                   RandomForestRegressor(400, min_samples_leaf=3, n_jobs=4, random_state=SEED))
            self.est = make_pipeline(prep, reg).fit(fill_gaps(X), y)
        return self

    def predict_log(self, df):
        X = df[self.features]
        return self.est.predict(fill_gaps(X) if self.kind in ("linear", "forest") else X)

    def predict(self, df):
        return np.exp(self.predict_log(df))


def same_as_last_year(df):
    """Naive baseline, falling back to older history when last year is missing."""
    return np.exp(fill_gaps(df[FEATURES]).yield_last_year).to_numpy()


def scores(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "R2": r2_score(y, p), "R2_log": r2_score(np.log(y), np.log(p)),
            "MAPE_%": 100 * mean_absolute_percentage_error(y, p),
            "MedianAE": median_absolute_error(y, p)}


def walk_forward(df, years, predict):
    """Predict each year with a model trained on the years before it."""
    parts = []
    for year in years:
        train, valid = df[(df.year < year) & (df.year > 2017)], df[df.year == year]
        parts.append(predict(train, valid))
    return np.concatenate(parts)


def tune(kind, space, df, y):
    best = None
    for params in ParameterSampler(space, N_TRIALS, random_state=SEED):
        p = walk_forward(df, VALID_YEARS, lambda a, b: Model(kind, **params).fit(a).predict(b))
        mae = mean_absolute_error(y, p)
        if best is None or mae < best[0]:
            best = (mae, params)
    print(f"{kind}: best validation MAE {best[0]:.3f} with {best[1]}", flush=True)
    return best[1]


def error_report(check):
    """Mean absolute error by crop, year and size of change since last year."""
    change = (check.yield_t_ha / check.last_year - 1).abs()
    groups = {"crop": check.crop.astype(str), "year": check.year,
              "change since last year": np.where(change > 0.2, "over 20%", "20% or less")}
    rows = []
    for name, key in groups.items():
        for value, g in check.groupby(key):
            rows.append({"group": name, "value": value, "rows": len(g),
                         "median_yield": g.yield_t_ha.median(),
                         "MAE_model": (g.predicted - g.yield_t_ha).abs().mean(),
                         "MAE_last_year": (g.last_year - g.yield_t_ha).abs().mean()})
    report = pd.DataFrame(rows).round(3)
    print("\n" + report.to_string(index=False))
    return report


def main():
    df = add_features(load())
    df = df[df.crop_last_year.notna()]  # a crop needs at least one year of history
    valid = pd.concat([df[df.year == y] for y in VALID_YEARS])
    test = pd.concat([df[df.year == y] for y in TEST_YEARS])
    print("rows per year:", df.year.value_counts().sort_index().to_dict())

    params = {"linear": {}, "forest": {},
              "lightgbm": tune("lightgbm", LGBM_SPACE, df, valid.yield_t_ha),
              "catboost": tune("catboost", CAT_SPACE, df, valid.yield_t_ha)}

    def evaluate(years, actual, features=FEATURES):
        out = {"same as last year": same_as_last_year(actual)}
        for kind, kw in params.items():
            out[kind] = walk_forward(df, years, lambda a, b: Model(kind, features, **kw).fit(a).predict(b))
        out["voting"] = np.sqrt(out["lightgbm"] * out["catboost"])  # average in log space
        return out

    results = []
    predictions = {}
    for name, years, actual in (("validation", VALID_YEARS, valid), ("test", TEST_YEARS, test)):
        predictions[name] = evaluate(years, actual)
        for model, p in predictions[name].items():
            results.append({"split": name, "model": model, **scores(actual.yield_t_ha, p)})
    for model, p in evaluate(VALID_YEARS, valid, FEATURES + WEATHER).items():
        if model != "same as last year":
            results.append({"split": "validation, with weather", "model": model,
                            **scores(valid.yield_t_ha, p)})
    table = pd.DataFrame(results).round(3)
    print(table.to_string(index=False))

    # LightGBM is used unless another model is clearly (over 2%) better on
    # validation: it is a single model, so it is simpler to explain.
    mae = table[table.split == "validation"].set_index("model").MAE.drop("same as last year")
    final = "lightgbm" if mae["lightgbm"] <= 1.02 * mae.min() else mae.idxmin()
    print("\nfinal model:", final)

    out = ROOT / "reports"
    table.to_csv(out / "model_comparison.csv", index=False)
    check = test[["year", "season", "district", "crop", "area_ha", "yield_t_ha"]].assign(
        last_year=predictions["test"]["same as last year"], predicted=predictions["test"][final])
    check.round(3).to_csv(out / "test_predictions.csv", index=False)
    error_report(check).to_csv(out / "error_by_group.csv", index=False)
    (out / "best_params.json").write_text(json.dumps(params, indent=2))

    # Refit on every season for the app.
    members = ["lightgbm", "catboost"] if final == "voting" else [final]
    bundle = {"kind": final, "features": FEATURES,
              "models": {m: Model(m, **params[m]).fit(df).est for m in members},
              "categories": {c: list(df[c].cat.categories) for c in CATEGORICAL},
              "params": {m: params[m] for m in members}, "trained_through": int(df.year.max()),
              "test_scores": table[(table.split == "test") & (table.model == final)]
              .iloc[0, 2:].astype(float).to_dict()}
    (ROOT / "models").mkdir(exist_ok=True)
    with open(ROOT / "models" / "model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print("saved models/model.pkl")


if __name__ == "__main__":
    main()
