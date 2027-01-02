"""SHAP plots for the final model, over the 2023 and 2024 rows.

These explain the saved model, which is trained on all years. They are not
a test of accuracy: see reports/model_comparison.csv for that.

Run: python src/explain.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from features import CATEGORICAL, ROOT, add_features, load
from predict import load_model, predict, shap_values

OUT = ROOT / "reports" / "figures"
NAMES = {
    "crop": "Crop", "district": "District", "season": "Season", "log_area": "Area (log ha)",
    "yield_last_year": "Yield last year", "yield_two_years_ago": "Yield two years ago",
    "past_median": "Median of past yields", "crop_last_year": "National crop median last year",
}
EXAMPLE = {"crop": "Maize", "district": "Anuradhapura", "season": "Maha", "year": 2024}


def save(name, title):
    plt.title(title, loc="left", fontweight="bold")
    plt.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close("all")
    print("saved", name)


def main():
    bundle = load_model()
    df = add_features(load())
    df = df[df.year.isin([2023, 2024]) & df.crop_last_year.notna()].reset_index(drop=True)
    values, base = shap_values(bundle, df)
    assert np.allclose(base + values.sum(axis=1), np.log(predict(bundle, df)), atol=1e-4)

    X = df[bundle["features"]]
    names = [NAMES[c] for c in X]
    importance = pd.Series(np.abs(values).mean(axis=0), names).sort_values(ascending=False)
    print(importance.round(3).to_string())

    bases = np.full(len(X), base)
    shap.plots.bar(shap.Explanation(values, bases, feature_names=names), show=False)
    plt.xlabel("Mean |SHAP value| (average effect on log yield)")
    save("06_shap_importance.png", "Which inputs the model relies on most")

    # Crop, district and season have no low-to-high order, so draw them grey.
    data = X.copy()
    for col in CATEGORICAL:
        data[col] = np.nan
    shap.plots.beeswarm(shap.Explanation(values, bases, data.astype(float).to_numpy(), feature_names=names),
                        show=False)
    plt.xlabel("SHAP value (effect on log yield)")
    save("07_shap_summary.png", "How each input moves the prediction")

    match = np.logical_and.reduce([df[k] == v for k, v in EXAMPLE.items()])
    i = int(np.flatnonzero(match)[0])
    row = [round(v, 2) if isinstance(v, float) else v for v in X.iloc[i]]
    shap.plots.waterfall(shap.Explanation(values[i], base, np.array(row, dtype=object),
                                          feature_names=names), show=False)
    p = predict(bundle, df.iloc[[i]])[0]
    save("08_shap_one_prediction.png",
         f"Why the model gives {p:.1f} t/ha: {EXAMPLE['crop']}, {EXAMPLE['district']}, Maha 2023/24\n\n")
    print("typical prediction:", round(np.exp(base), 2), "t/ha")
    print("effects as multipliers:", dict(zip(names, np.exp(values[i]).round(2))))


if __name__ == "__main__":
    main()
