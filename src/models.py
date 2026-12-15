"""Candidate models. All predict a dollar rate; learned targets are log(rate per mile)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from features import ORIGIN


def target(frame: pd.DataFrame) -> np.ndarray:
    return np.log(frame["posted_rate"] / frame["distance"]).to_numpy()


def quarter_end_ramp(date: pd.Series) -> np.ndarray:
    """0 until day 55 of the quarter, then rising linearly to about 1 at quarter end."""
    day = (date - date.dt.to_period("Q").dt.start_time).dt.days
    return np.clip((day - 55) / 35.0, 0.0, None).to_numpy()


class MedianRPM:
    """Baseline: distance x median rate-per-mile of the equipment type."""

    def fit(self, frame, x):
        rpm = frame["posted_rate"] / frame["distance"]
        self.rpm = rpm.groupby(frame["equipment"]).median()
        return self

    def predict(self, frame, x):
        return frame["distance"].to_numpy() * frame["equipment"].map(self.rpm).to_numpy()


class Boosted:
    """Gradient boosting on log rate-per-mile with absolute-error loss."""

    def __init__(self, extra: tuple[str, ...] = ()):
        self.extra = extra  # raw columns to append, used for the quote_signal ablation

    def _matrix(self, frame, x):
        return x.assign(**{c: frame[c] for c in self.extra}) if self.extra else x

    def fit(self, frame, x):
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=900,
            max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
            early_stopping=False, random_state=42,
        ).fit(self._matrix(frame, x), target(frame))
        return self

    def predict(self, frame, x):
        return frame["distance"].to_numpy() * np.exp(self.model.predict(self._matrix(frame, x)))


class Robust:
    """Huber regression (outlier resistant, extrapolates smoothly).

    trend=True adds a linear time term, quarter_end=True a ramp over roughly the
    last five weeks of each calendar quarter. `boost` adds a small boosted model
    on the linear residuals to pick up interactions.
    """

    def __init__(self, trend: bool = False, quarter_end: bool = False,
                 boost: bool = False, recent_days: int | None = 60):
        self.trend, self.quarter_end = trend, quarter_end
        self.boost, self.recent_days = boost, recent_days

    def _matrix(self, frame, x):
        x = x.copy()
        if self.trend:
            x["t"] = (frame["date"] - ORIGIN).dt.days / 100.0
        if self.quarter_end:
            x["quarter_end"] = quarter_end_ramp(frame["date"])
        return x

    def fit(self, frame, x):
        y = target(frame)
        m = self._matrix(frame, x)
        self.scaler = StandardScaler().fit(m)
        z = self.scaler.transform(m)
        self.linear = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=2000).fit(z, y)
        resid = y - self.linear.predict(z)
        # Level correction: the price level drifts, so anchor to the latest weeks.
        self.offset = 0.0
        if self.recent_days:
            cut = frame["date"].max() - pd.Timedelta(days=self.recent_days)
            self.offset = float(np.median(resid[(frame["date"] > cut).to_numpy()]))
        self.trees = None
        if self.boost:
            # Calendar/market columns are left to the linear part.
            self.cols = [c for c in x.columns if not c.startswith(("market", "dow"))]
            self.trees = HistGradientBoostingRegressor(
                loss="absolute_error", learning_rate=0.03, max_iter=300,
                max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=2.0,
                early_stopping=False, random_state=42,
            ).fit(x[self.cols], resid - self.offset)
        return self

    def predict(self, frame, x):
        log_rpm = self.linear.predict(self.scaler.transform(self._matrix(frame, x))) + self.offset
        if self.trees is not None:
            log_rpm = log_rpm + self.trees.predict(x[self.cols])
        return frame["distance"].to_numpy() * np.exp(log_rpm)
