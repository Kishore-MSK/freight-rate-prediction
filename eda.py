"""Regenerate the report's exploratory figures into reports/."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))
from features import ROOT, build, clean, daily_market, load  # noqa: E402
from models import Robust  # noqa: E402

OUT = ROOT / "reports"
COLOR = "#064A56"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    train_raw, valid = load("train_test.csv"), load("validation.csv")

    # quote_signal: share of loads where it is within 2% of the true rate per mile,
    # and its correlation with distance (which validation data can also show).
    rpm = train_raw["posted_rate"] / train_raw["distance"]
    near = ((train_raw["quote_signal"] / rpm - 1).abs() < 0.02)
    share = 100 * near.groupby(train_raw["date"].dt.month).mean()
    both = [train_raw, valid]
    corr = {}
    for frame in both:
        for month, g in frame.groupby(frame["date"].dt.month):
            corr[month] = g["quote_signal"].corr(g["distance"])
    names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    a.bar(names[:10], share.to_numpy(), color=COLOR)
    style(a, "Loads where quote_signal is within 2% of the actual rate per mile (%)")
    b.bar(names, [corr[m] for m in range(1, 13)], color=[COLOR] * 10 + ["#C2571A"] * 2)
    b.axhline(0, color="#455A60", linewidth=0.8)
    style(b, "Correlation of quote_signal with distance (orange = validation months)")
    save(fig, "fig_quote_signal.png")

    # Price level over time after removing distance, equipment, lane and market effects.
    train = clean(train_raw, train_raw["weight"].abs().median())
    market = daily_market(train)
    x = build(train, market)
    model = Robust(recent_days=None).fit(train, x)
    resid = np.log(train["posted_rate"] / model.predict(train, x))
    keep = resid.abs() < 0.25
    daily = 100 * resid[keep].groupby(train.loc[keep, "date"]).median()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(daily.index, daily, color=COLOR, linewidth=1.3)
    for end in ("2025-03-31", "2025-06-30", "2025-09-30"):
        ax.axvline(np.datetime64(end), color="#C2571A", linestyle="--", linewidth=1)
    style(ax, "Price level not explained by load or market features (%, dashed = quarter end)")
    save(fig, "fig_price_level.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.scatter(train["distance"], train["posted_rate"] / train["distance"], s=2, alpha=0.15, color=COLOR)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    ax.set_xlabel("Distance (miles)")
    style(ax, "Rate per mile ($, log scale): a clear curve plus scattered anomalies")
    save(fig, "fig_rpm_distance.png")


if __name__ == "__main__":
    main()
