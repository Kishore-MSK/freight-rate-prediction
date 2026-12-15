"""Rolling-origin backtests plus an unseen-city holdout. Writes reports/validation_results.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from features import ROOT, build, clean, daily_market, load  # noqa: E402
from models import Boosted, MedianRPM, Robust  # noqa: E402

# (last training day, last test day). Each test window is two months, like Nov-Dec.
FOLDS = [
    ("2025-03-31", "2025-05-31"), ("2025-04-30", "2025-06-30"), ("2025-05-31", "2025-07-31"),
    ("2025-06-30", "2025-08-31"), ("2025-07-31", "2025-09-30"), ("2025-08-31", "2025-10-31"),
]

MODELS = {
    "median rate-per-mile": lambda: MedianRPM(),
    "boosted trees": lambda: Boosted(),
    "boosted trees + quote_signal": lambda: Boosted(extra=("quote_signal",)),
    "robust linear": lambda: Robust(recent_days=None),
    "robust linear + recent level": lambda: Robust(),
    "robust linear + time trend": lambda: Robust(trend=True, recent_days=None),
    "robust linear + recent level + boost": lambda: Robust(boost=True),
    "robust linear + quarter-end + recent level": lambda: Robust(quarter_end=True),
    "robust linear + trend + quarter-end": lambda: Robust(trend=True, quarter_end=True, recent_days=None),
    "robust linear + trend + quarter-end + boost": lambda: Robust(
        trend=True, quarter_end=True, boost=True, recent_days=None),
}


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = np.abs(pred - actual)
    ape = err / actual
    # "typical" = loads that are not price anomalies (within 25% of prediction)
    typical = ape < 0.25
    return {
        "MAE": err.mean(), "RMSE": np.sqrt((err**2).mean()),
        "MedAPE%": 100 * np.median(ape), "MAE_typical": err[typical].mean(),
        "typical_share%": 100 * typical.mean(),
    }


def run(train: pd.DataFrame, test: pd.DataFrame, factory) -> np.ndarray:
    fill = train["weight"].abs().median()
    a, b = clean(train, fill), clean(test, fill)
    market = daily_market(a, b)
    model = factory().fit(a, build(a, market))
    return model.predict(b, build(b, market))


def main() -> None:
    data = load("train_test.csv")
    rows = []
    for train_end, test_end in FOLDS:
        train = data[data["date"] <= train_end]
        test = data[(data["date"] > train_end) & (data["date"] <= test_end)]
        for name, factory in MODELS.items():
            pred = run(train, test, factory)
            rows.append({"split": f"test to {test_end}", "model": name,
                         **metrics(test["posted_rate"].to_numpy(), pred)})

    # Unseen cities: drop 8 cities from training, score only loads that touch them.
    cities = np.array(sorted(set(data["pickup"]) | set(data["delivery"])))
    rng = np.random.default_rng(42)
    for rep in range(3):
        held = set(rng.choice(cities, 8, replace=False))
        touches = data["pickup"].isin(held) | data["delivery"].isin(held)
        train = data[(data["date"] <= "2025-08-31") & ~touches]
        test = data[(data["date"] > "2025-08-31") & touches]
        for name, factory in MODELS.items():
            pred = run(train, test, factory)
            rows.append({"split": f"unseen cities {rep + 1}", "model": name,
                         **metrics(test["posted_rate"].to_numpy(), pred)})

    results = pd.DataFrame(rows)
    (ROOT / "reports").mkdir(exist_ok=True)
    results.round(3).to_csv(ROOT / "reports" / "validation_results.csv", index=False)
    results["group"] = np.where(results["split"].str.startswith("unseen"), "unseen cities", "time backtest")
    summary = results.groupby(["group", "model"], sort=False)[
        ["MAE", "RMSE", "MedAPE%", "MAE_typical", "typical_share%"]].mean()
    print(results.pivot(index="model", columns="split", values="MedAPE%").round(2).to_string())
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
