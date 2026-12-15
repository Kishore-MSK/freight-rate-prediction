"""Fit the final model on all labelled data and write both prediction files.

    python train.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from features import DATA, ROOT, build, city_table, clean, daily_market, load  # noqa: E402
from models import Robust  # noqa: E402


def main() -> None:
    train_raw = load("train_test.csv")
    valid_raw = load("validation.csv")
    fill = train_raw["weight"].abs().median()
    train, valid = clean(train_raw, fill), clean(valid_raw, fill)
    market = daily_market(train, valid)

    model = Robust(trend=True, quarter_end=True, boost=True, recent_days=None)
    model.fit(train, build(train, market))

    # 1) The 12,000 validation loads, in template order.
    pred = pd.Series(model.predict(valid, build(valid, market)), index=valid["load_id"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(pred).round(2)
    assert template["predicted_rate"].notna().all(), "unmatched load_id"
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    # 2) The fixed December lane. The inputs lack coordinates and market_index:
    #    coordinates come from the city table, market_index from that day's loads.
    path = DATA / "december_chart_inputs.csv"
    original = pd.read_csv(path)
    dec = original.assign(date=pd.to_datetime(original["date"]), weight_missing=0.0)
    cities = city_table(train, valid)
    for side in ("pickup", "delivery"):
        dec[f"{side}_lat"] = dec[side].map(cities["lat"])
        dec[f"{side}_lon"] = dec[side].map(cities["lon"])
    original["predicted_rate"] = np.round(model.predict(dec, build(dec, market)), 2)
    original.to_csv(path, index=False)

    print(f"Wrote {len(template):,} predictions to validation_predictions.csv")
    print(f"December lane: ${original.predicted_rate.min():.0f} - ${original.predicted_rate.max():.0f}")


if __name__ == "__main__":
    main()
