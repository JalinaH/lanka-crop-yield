"""Load the dataset and build model features.

Every history feature uses earlier years only, so nothing from the season
being predicted (or later) leaks into its own inputs.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "lanka_crop_yield.csv"
MIN_AREA = 5  # smaller plots have unreliable yields because of rounding

KEYS = ["crop", "district", "season"]
CATEGORICAL = KEYS
HISTORY = ["yield_last_year", "yield_two_years_ago", "past_median", "crop_last_year"]
WEATHER = ["rain_mm", "rainy_days", "temp_mean_c", "temp_max_c"]
# Weather is tested in train.py but left out of the final model: it did not
# improve validation error, and it is unknown when a crop is planted.
FEATURES = CATEGORICAL + ["log_area"] + HISTORY


def load():
    df = pd.read_csv(DATA)
    return df[df.area_ha >= MIN_AREA].reset_index(drop=True)


def add_features(df):
    df = df.sort_values("year").reset_index(drop=True)
    for years, name in ((1, "yield_last_year"), (2, "yield_two_years_ago")):
        past = df[KEYS + ["year", "yield_t_ha"]].rename(columns={"yield_t_ha": name})
        df = df.merge(past.assign(year=past.year + years), on=KEYS + ["year"], how="left")
    # Median of all earlier years for the same crop, district and season.
    df["past_median"] = df.groupby(KEYS).yield_t_ha.transform(
        lambda s: s.shift().expanding().median())
    # National median for the same crop and season, one year earlier.
    national = df.groupby(["crop", "season", "year"]).yield_t_ha.median()
    national = national.rename("crop_last_year").reset_index()
    df = df.merge(national.assign(year=national.year + 1),
                  on=["crop", "season", "year"], how="left")
    df["log_area"] = np.log(df.area_ha)
    for col in CATEGORICAL:
        df[col] = pd.Categorical(df[col], sorted(df[col].unique()))
    return df
