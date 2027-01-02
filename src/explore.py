"""Draw the data exploration charts used in the report.

Rows with an area under 5 ha are left out: their yields are unreliable
because the source rounds both area and production.
Run: python src/explore.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "lanka_crop_yield.csv"
OUT = ROOT / "reports" / "figures"
MIN_AREA = 5

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "grid.color": GRID, "savefig.dpi": 200, "savefig.bbox": "tight",
})
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", name)


def yield_by_crop(df):
    order = df.groupby("crop").yield_t_ha.median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot([df.loc[df.crop == c, "yield_t_ha"] for c in order], vert=False, widths=0.55,
               patch_artist=True, showfliers=True,
               boxprops={"facecolor": "#9dc8f7", "edgecolor": BLUE},
               medianprops={"color": INK, "linewidth": 2},
               whiskerprops={"color": BLUE}, capprops={"color": BLUE},
               flierprops={"marker": "o", "markersize": 3, "markerfacecolor": BLUE,
                           "markeredgecolor": "none", "alpha": 0.4})
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(PLAIN)
    ax.grid(axis="x")
    ax.set_xlabel("Yield (t/ha, log scale)")
    ax.set_title("Crop type explains most of the difference in yield")
    save(fig, "01_yield_by_crop.png")


def maha_vs_yala(df):
    m = df.groupby(["crop", "season"]).yield_t_ha.median().unstack().dropna()
    m = m.sort_values("Maha")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(m))
    ax.hlines(y, m.min(axis=1), m.max(axis=1), color="#c2c2c2", linewidth=2, zorder=1)
    ax.scatter(m.Maha, y, s=60, color=BLUE, edgecolor="white", label="Maha", zorder=3)
    ax.scatter(m.Yala, y, s=60, color=ORANGE, edgecolor="white", marker="D", label="Yala", zorder=2)
    ax.set_yticks(y, m.index)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(PLAIN)
    ax.grid(axis="x")
    ax.set_xlabel("Median district yield (t/ha, log scale)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Median yields in Maha and Yala")
    save(fig, "02_maha_vs_yala.png")


def district_heatmap(df):
    top = df.crop.value_counts().index[:11]
    d = df[df.crop.isin(top)]
    ratio = d.groupby(["district", "crop"]).yield_t_ha.median().unstack()
    ratio = ratio / d.groupby("crop").yield_t_ha.median()
    ratio = ratio.loc[ratio.median(axis=1).sort_values(ascending=False).index, sorted(top)]
    cmap = LinearSegmentedColormap.from_list("d", ["#c4501a", "#efefef", "#1757ac"])
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(8.5, 8))
    im = ax.imshow(np.log2(ratio), cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ratio.columns)), ratio.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(ratio)), ratio.index)
    ax.set_xticks(np.arange(-.5, len(ratio.columns)), minor=True)
    ax.set_yticks(np.arange(-.5, len(ratio)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(im, ax=ax, shrink=0.5, ticks=[-1, 0, 1], extend="both")
    bar.ax.set_yticklabels(["half", "national median", "double"])
    bar.outline.set_visible(False)
    ax.set_title("District yield compared with the crop's national median\n(blank = not enough data)")
    save(fig, "03_district_crop_heatmap.png")


def yield_over_time(df):
    usual = df.groupby(["crop", "district", "season"]).yield_t_ha.transform("median")
    d = df.assign(index=100 * df.yield_t_ha / usual)
    g = d.groupby(["year", "season"])["index"]
    q = g.quantile([.25, .5, .75]).unstack().reset_index().sort_values(["year", "season"])
    label = [f"{'M' if s == 'Maha' else 'Y'} {str(y)[2:]}" for y, s in zip(q.year, q.season)]
    x = np.arange(len(q))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.fill_between(x, q[.25], q[.75], color=BLUE, alpha=0.15, linewidth=0, label="Middle half of rows")
    ax.plot(x, q[.5], color=BLUE, linewidth=2, marker="o", markersize=5, label="Median")
    ax.axhline(100, color="#c2c2c2", linewidth=1)
    ax.set_xticks(x, label)
    ax.grid(axis="y")
    ax.set_ylabel("Yield index (100 = usual)")
    ax.set_xlabel("Season (M = Maha, Y = Yala) and harvest year")
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Yield compared with what is usual for the same crop, district and season")
    save(fig, "04_yield_over_time.png")
    return q


def last_year_vs_this_year(df):
    keys = ["crop", "district", "season"]
    prev = df[keys + ["year", "yield_t_ha"]].assign(year=df.year + 1)
    d = df.merge(prev, on=keys + ["year"], suffixes=("", "_last"))
    change = 100 * (d.yield_t_ha / d.yield_t_ha_last - 1).abs()
    fig, ax = plt.subplots(figsize=(6, 6))
    lim = (0.05, 60)
    ax.plot(lim, lim, color="#c2c2c2", linewidth=1)
    ax.scatter(d.yield_t_ha_last, d.yield_t_ha, s=10, color=BLUE, alpha=0.3, edgecolor="none")
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, aspect="equal",
           xlabel="Yield one year earlier (t/ha, log scale)", ylabel="Yield (t/ha, log scale)")
    ax.xaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_major_formatter(PLAIN)
    ax.grid(True)
    ax.set_title("Last year's yield is already a strong predictor")
    ax.text(0.04, 0.95, f"{len(d):,} pairs\nmedian change {change.median():.0f}%",
            transform=ax.transAxes, va="top", color=MUTED)
    save(fig, "05_last_year_vs_this_year.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    used = df[df.area_ha >= MIN_AREA].copy()
    print(f"{len(df)} rows, {len(used)} with at least {MIN_AREA} ha")
    yield_by_crop(used)
    maha_vs_yala(used)
    district_heatmap(used)
    print(yield_over_time(used).round(0).to_string(index=False))
    last_year_vs_this_year(used)


if __name__ == "__main__":
    main()
