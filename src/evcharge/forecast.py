"""Day-ahead electricity price forecasting.

Two models are provided:

* :class:`SeasonalNaiveForecaster` – average of the same slot over the last
  week. A strong, transparent baseline that any learned model must beat.
* :class:`GBMForecaster` – gradient-boosted trees that learn a correction on
  top of that weekly profile from calendar and lag features, plus quantile
  models so the scheduler can plan against an upper-quantile (risk-averse)
  price curve. Add exogenous columns (demand, temperature, solar forecast)
  in :func:`make_features` to get real gains on market data.

Both expose ``fit(history)`` and ``predict(start, horizon)`` where ``history``
is a half-hourly :class:`pandas.Series`. Forecasts are made recursively-free:
only lags at least ``horizon`` slots old are used, so a single model produces
a full day-ahead curve without feeding its own predictions back in.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import SLOT_MINUTES, SLOTS_PER_DAY

FREQ = f"{SLOT_MINUTES}min"


def _future_index(history: pd.Series, start: pd.Timestamp | None, horizon: int) -> pd.DatetimeIndex:
    if start is None:
        start = history.index[-1] + pd.Timedelta(minutes=SLOT_MINUTES)
    return pd.date_range(start, periods=horizon, freq=FREQ)


@dataclass
class SeasonalNaiveForecaster:
    """Same-slot average over the last ``days`` fully known days.

    Simple, robust and hard to beat when you have no exogenous drivers
    (demand, weather, fuel prices): it captures the daily shape and the
    current price level while averaging away a lot of the noise.
    """

    days: int = 7

    def fit(self, history: pd.Series) -> SeasonalNaiveForecaster:
        if len(history) < self.days * SLOTS_PER_DAY:
            raise ValueError(f"Need at least {self.days} days of history.")
        self._history = history
        return self

    def predict(self, start: pd.Timestamp | None = None, horizon: int = SLOTS_PER_DAY) -> pd.Series:
        idx = _future_index(self._history, start, horizon)
        first_day = int(np.ceil(horizon / SLOTS_PER_DAY))
        cols = [self._history.reindex(idx - pd.Timedelta(days=d)).to_numpy()
                for d in range(first_day, first_day + self.days)]
        pred = np.nanmean(np.column_stack(cols), axis=1)
        return pd.Series(pred, index=idx, name="forecast")


def make_features(index: pd.DatetimeIndex, history: pd.Series, min_lag_slots: int) -> pd.DataFrame:
    """Calendar + lag features for each timestamp in ``index``.

    Lags are restricted to at least ``min_lag_slots`` so they are known at
    forecast time for the whole horizon.
    """
    hour = index.hour + index.minute / 60.0
    X = pd.DataFrame(index=index)
    X["slot"] = index.hour * 2 + index.minute // SLOT_MINUTES
    X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    X["dow"] = index.dayofweek
    X["weekend"] = (index.dayofweek >= 5).astype(int)
    X["doy_sin"] = np.sin(2 * np.pi * index.dayofyear / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * index.dayofyear / 365.25)

    day_lags = sorted({d for d in (1, 2, 7) if d * SLOTS_PER_DAY >= min_lag_slots} | {7})
    for d in day_lags:
        X[f"lag_{d}d"] = history.reindex(index - pd.Timedelta(days=d)).to_numpy()

    # Same-slot average over the last week of *known* days: a smooth seasonal profile.
    first_day = int(np.ceil(min_lag_slots / SLOTS_PER_DAY))
    same_slot = np.column_stack([
        history.reindex(index - pd.Timedelta(days=d)).to_numpy() for d in range(first_day, first_day + 7)
    ])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        X["slot_mean_7d"] = np.nanmean(same_slot, axis=1)

    # Rolling level of the most recent fully-known day, aligned to the forecast origin.
    shift = pd.Timedelta(minutes=SLOT_MINUTES * min_lag_slots)
    roll_mean = history.rolling(SLOTS_PER_DAY, min_periods=SLOTS_PER_DAY // 2).mean()
    roll_std = history.rolling(SLOTS_PER_DAY, min_periods=SLOTS_PER_DAY // 2).std()
    X["level_24h"] = roll_mean.reindex(index - shift).to_numpy()
    X["vol_24h"] = roll_std.reindex(index - shift).to_numpy()
    return X


@dataclass
class GBMForecaster:
    """Gradient-boosted day-ahead forecaster with optional quantile heads.

    Parameters
    ----------
    horizon:
        Number of 30-minute slots the model is trained to forecast ahead.
        Lags shorter than this are never used.
    quantiles:
        Extra quantiles to fit (e.g. ``(0.1, 0.9)``). The point forecast is
        always the conditional mean (squared-error loss).
    """

    horizon: int = SLOTS_PER_DAY
    quantiles: tuple[float, ...] = (0.1, 0.9)
    max_iter: int = 80
    learning_rate: float = 0.03
    max_depth: int = 2
    random_state: int = 0
    _models: dict = field(default_factory=dict, init=False, repr=False)

    def _new_model(self, loss: str, q: float | None = None) -> HistGradientBoostingRegressor:
        kw = dict(max_iter=self.max_iter, learning_rate=self.learning_rate,
                  max_depth=self.max_depth, min_samples_leaf=100, l2_regularization=5.0,
                  random_state=self.random_state)
        if loss == "quantile":
            return HistGradientBoostingRegressor(loss="quantile", quantile=q, **kw)
        return HistGradientBoostingRegressor(loss="squared_error", **kw)

    def fit(self, history: pd.Series) -> GBMForecaster:
        if len(history) < 14 * SLOTS_PER_DAY:
            raise ValueError("Need at least 14 days of history to train the GBM forecaster.")
        X = make_features(history.index, history, self.horizon)
        # Learn a correction on top of the weekly same-slot profile. Shallow,
        # regularised trees on the residual generalise far better on a few
        # months of data than trees on the raw price.
        y = history.to_numpy() - X["slot_mean_7d"].to_numpy()
        ok = ~X.isna().any(axis=1).to_numpy()
        X, y = X[ok], y[ok]
        self._history = history
        self._models = {"mean": self._new_model("squared_error").fit(X, y)}
        for q in self.quantiles:
            self._models[q] = self._new_model("quantile", q).fit(X, y)
        self.feature_names_ = list(X.columns)
        return self

    def predict(self, start: pd.Timestamp | None = None, horizon: int | None = None,
                *, quantile: float | None = None) -> pd.Series:
        """Point (or quantile) forecast for ``horizon`` slots from ``start``."""
        horizon = horizon or self.horizon
        if horizon > self.horizon:
            raise ValueError(f"Model was trained for horizon<={self.horizon} slots.")
        idx = _future_index(self._history, start, horizon)
        X = make_features(idx, self._history, self.horizon)
        X = X.fillna(X.mean()).fillna(0.0)
        key = "mean" if quantile is None else quantile
        if key not in self._models:
            raise KeyError(f"Quantile {quantile} was not fitted; available: {self.quantiles}")
        pred = self._models[key].predict(X) + X["slot_mean_7d"].to_numpy()
        pred = np.clip(pred, 0.01, None)
        return pd.Series(pred, index=idx, name="forecast")

    def predict_interval(self, start: pd.Timestamp | None = None,
                         horizon: int | None = None) -> pd.DataFrame:
        """Mean forecast plus every fitted quantile, as columns."""
        cols = {"mean": self.predict(start, horizon)}
        for q in self.quantiles:
            cols[f"q{int(q * 100):02d}"] = self.predict(start, horizon, quantile=q)
        df = pd.DataFrame(cols)
        qcols = sorted(c for c in df.columns if c.startswith("q"))
        df[qcols] = np.sort(df[qcols].to_numpy(), axis=1)  # guard against quantile crossing
        return df


def mae(actual: pd.Series, forecast: pd.Series) -> float:
    a, f = actual.align(forecast, join="inner")
    return float(np.mean(np.abs(a - f)))


def backtest(forecaster_factory, prices: pd.Series, *, train_days: int = 60,
             test_days: int = 14, horizon: int = SLOTS_PER_DAY) -> pd.DataFrame:
    """Rolling-origin backtest: refit each day, forecast the next ``horizon`` slots.

    Returns a DataFrame of per-day MAE.
    """
    rows = []
    origins = pd.date_range(prices.index[0] + pd.Timedelta(days=train_days),
                            periods=test_days, freq="D")
    for origin in origins:
        hist = prices[prices.index < origin]
        actual = prices[(prices.index >= origin)].iloc[:horizon]
        if len(actual) < horizon:
            break
        model = forecaster_factory().fit(hist)
        fc = model.predict(origin, horizon)
        rows.append({"origin": origin, "mae": mae(actual, fc)})
    return pd.DataFrame(rows).set_index("origin")
