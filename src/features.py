"""Loading, cleaning and feature construction shared by validation and training."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ORIGIN = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def clean(frame: pd.DataFrame, weight_fill: float) -> pd.DataFrame:
    """Fix sign-flipped weights and fill gaps. `weight_fill` must come from training data."""
    out = frame.copy()
    out["weight_missing"] = out["weight"].isna().astype(float)
    out["weight"] = out["weight"].abs().fillna(weight_fill)
    return out


def daily_market(*frames: pd.DataFrame) -> pd.Series:
    """Median market_index per calendar day.

    The row-level value is a noisy (and sometimes missing) reading of a daily
    signal, so the daily median both denoises and imputes it. Only features are
    used here, never the target.
    """
    pooled = pd.concat([f[["date", "market_index"]] for f in frames])
    return pooled.groupby("date")["market_index"].median()


def city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            part = f[[side, f"{side}_lat", f"{side}_lon"]]
            parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def build(frame: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Numeric design matrix. quote_signal is deliberately excluded (see report)."""
    d = frame["distance"].to_numpy(float)
    log_d = np.log(d)
    x: dict[str, np.ndarray] = {
        "log_distance": log_d,
        "log_distance_sq": (log_d - 6.8) ** 2,
        "log_distance_cu": (log_d - 6.8) ** 3,
        "inv_distance": 100.0 / d,
        "weight": frame["weight"].to_numpy(float) / 1e4,
        "weight_missing": frame["weight_missing"].to_numpy(float),
    }
    for name in EQUIPMENT[1:]:
        flag = (frame["equipment"] == name).to_numpy(float)
        x[f"is_{name.lower()}"] = flag
        x[f"{name.lower()}_x_log_distance"] = flag * (log_d - 6.8)
    for side in ("pickup", "delivery"):
        lat = (frame[f"{side}_lat"].to_numpy(float) - 35.0) / 10.0
        lon = (frame[f"{side}_lon"].to_numpy(float) + 90.0) / 20.0
        x[f"{side}_lat"], x[f"{side}_lon"] = lat, lon
        x[f"{side}_lat_sq"], x[f"{side}_lon_sq"] = lat**2, lon**2
        x[f"{side}_lat_lon"] = lat * lon
    level = frame["date"].map(market).to_numpy(float)
    x["market_day"] = level
    x["market_day_sq"] = (level - 1.05) ** 2
    dow = frame["date"].dt.dayofweek.to_numpy()
    x["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    x["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    return pd.DataFrame(x, index=frame.index)
