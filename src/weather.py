"""Add seasonal rainfall and temperature to the crop table.

Daily weather comes from the Open-Meteo historical API (CC BY 4.0), using
one point per district (its main town). Seasons: Maha = September to
March, Yala = May to August.
Run: python src/weather.py   (safe to rerun, finished districts are kept)
"""
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "raw" / "weather"
CROPS = ROOT / "data" / "processed" / "crops.csv"
OUT = ROOT / "data" / "processed" / "lanka_crop_yield.csv"
URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "2016-09-01", "2024-08-31"
DAILY = ["precipitation_sum", "temperature_2m_mean", "temperature_2m_max"]

POINTS = {
    "Colombo": (6.93, 79.86), "Gampaha": (7.09, 79.99), "Kalutara": (6.58, 79.96),
    "Kandy": (7.29, 80.64), "Matale": (7.47, 80.62), "Nuwara Eliya": (6.97, 80.78),
    "Galle": (6.05, 80.22), "Matara": (5.95, 80.54), "Hambantota": (6.12, 81.12),
    "Jaffna": (9.66, 80.02), "Mannar": (8.98, 79.90), "Vavuniya": (8.75, 80.50),
    "Mullaitivu": (9.27, 80.81), "Kilinochchi": (9.38, 80.40), "Batticaloa": (7.72, 81.69),
    "Ampara": (7.30, 81.67), "Trincomalee": (8.57, 81.23), "Kurunegala": (7.49, 80.36),
    "Puttalam": (8.03, 79.83), "Anuradhapura": (8.31, 80.40), "Polonnaruwa": (7.94, 81.00),
    "Badulla": (6.99, 81.06), "Monaragala": (6.87, 81.35), "Ratnapura": (6.68, 80.40),
    "Kegalle": (7.25, 80.35),
}


def fetch(district, lat, lon):
    path = CACHE / f"{district.replace(' ', '_')}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["time"])
    params = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
              "daily": ",".join(DAILY), "timezone": "Asia/Colombo"}
    for _ in range(10):
        r = requests.get(URL, params=params, timeout=90)
        if r.status_code != 429:
            break
        print("  rate limit reached, waiting 60 seconds")
        time.sleep(60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["daily"])
    df.to_csv(path, index=False)
    time.sleep(20)  # stay under the free per-minute limit
    return pd.read_csv(path, parse_dates=["time"])


def by_season(daily):
    """Return one row per season, labelled with its harvest year."""
    month = daily.time.dt.month
    daily = daily.assign(season=None, year=daily.time.dt.year + (month >= 9))
    daily.loc[(month >= 9) | (month <= 3), "season"] = "Maha"
    daily.loc[month.between(5, 8), "season"] = "Yala"
    daily = daily.dropna(subset=["season"])
    return daily.groupby(["year", "season"], as_index=False).agg(
        rain_mm=("precipitation_sum", "sum"),
        rainy_days=("precipitation_sum", lambda s: int((s >= 1).sum())),
        temp_mean_c=("temperature_2m_mean", "mean"),
        temp_max_c=("temperature_2m_max", "mean"),
    ).round(2)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = []
    for district, (lat, lon) in POINTS.items():
        print(district)
        parts.append(by_season(fetch(district, lat, lon)).assign(district=district))
    weather = pd.concat(parts)
    df = pd.read_csv(CROPS).merge(weather, on=["year", "season", "district"],
                                  how="left", validate="many_to_one")
    print("rows:", len(df), "| rows without weather:", int(df.rain_mm.isna().sum()))
    df.to_csv(OUT, index=False)
    print("Saved", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
