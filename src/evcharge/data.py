"""Electricity price data: a realistic synthetic generator and a CSV loader.

Prices are modelled on a day-ahead spot market with 30-minute settlement
periods (e.g. JEPX in Japan), in currency units per kWh. The synthetic
generator reproduces the main structure seen in real markets:

* a morning and an evening demand peak,
* a midday "solar dip" that deepens in spring/summer,
* cheaper weekends,
* slow seasonal drift,
* autocorrelated noise and occasional scarcity spikes.

That makes it good enough to develop and test forecasting and scheduling
logic without needing market data access.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SLOT_MINUTES = 30
SLOTS_PER_DAY = 24 * 60 // SLOT_MINUTES


def synthetic_prices(
    start: str | pd.Timestamp = "2026-01-01",
    days: int = 120,
    *,
    base: float = 12.0,
    seed: int | None = 7,
    tz: str = "Asia/Tokyo",
) -> pd.Series:
    """Generate a synthetic half-hourly price series.

    Parameters
    ----------
    start:
        First timestamp (local time).
    days:
        Number of days to generate.
    base:
        Average price level per kWh.
    seed:
        Random seed for reproducibility.
    tz:
        Time zone of the index.

    Returns
    -------
    pandas.Series indexed by a tz-aware DatetimeIndex, named ``"price"``.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(
        pd.Timestamp(start).tz_localize(tz) if pd.Timestamp(start).tzinfo is None else start,
        periods=days * SLOTS_PER_DAY,
        freq=f"{SLOT_MINUTES}min",
    )
    hour = idx.hour + idx.minute / 60.0
    doy = idx.dayofyear.to_numpy()

    # Daily shape: two demand peaks.
    morning = 4.0 * np.exp(-0.5 * ((hour - 8.5) / 1.4) ** 2)
    evening = 6.5 * np.exp(-0.5 * ((hour - 18.5) / 1.8) ** 2)
    night_trough = -3.0 * np.exp(-0.5 * ((hour - 3.5) / 2.2) ** 2)

    # Solar dip: strongest around the spring/summer, centred on noon.
    solar_strength = 2.5 + 2.0 * np.sin(2 * np.pi * (doy - 80) / 365.0)
    solar = -solar_strength * np.exp(-0.5 * ((hour - 12.5) / 2.0) ** 2)

    weekend = np.where(idx.dayofweek >= 5, -1.8, 0.0)
    seasonal = 1.5 * np.cos(2 * np.pi * (doy - 20) / 365.0)  # winter is pricier

    # AR(1) noise, so errors persist for a few hours like real markets.
    noise = np.empty(len(idx))
    eps = rng.normal(0.0, 0.6, len(idx))
    noise[0] = eps[0]
    for i in range(1, len(idx)):
        noise[i] = 0.92 * noise[i - 1] + eps[i]

    # Occasional evening scarcity spikes.
    spikes = np.zeros(len(idx))
    spike_mask = (rng.random(len(idx)) < 0.004) & (hour >= 16) & (hour <= 21)
    spikes[spike_mask] = rng.gamma(2.0, 6.0, spike_mask.sum())
    spikes = pd.Series(spikes).rolling(3, min_periods=1).max().to_numpy()

    price = base + morning + evening + night_trough + solar + weekend + seasonal + noise + spikes
    price = np.clip(price, 0.01, None)  # floor at 0.01 (JEPX minimum bid)
    return pd.Series(np.round(price, 2), index=idx, name="price")


def load_prices(path: str | Path, *, time_col: str = "timestamp", price_col: str = "price",
                tz: str | None = "Asia/Tokyo") -> pd.Series:
    """Load a price series from CSV.

    The file needs a timestamp column and a price column (per kWh). Timestamps
    without a time zone are localised to ``tz``. The series is sorted, de-duplicated
    and resampled to the regular 30-minute grid (forward-filling short gaps).
    """
    df = pd.read_csv(path)
    missing = {time_col, price_col} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing column(s): {sorted(missing)}")
    ts = pd.to_datetime(df[time_col])
    if ts.dt.tz is None and tz is not None:
        ts = ts.dt.tz_localize(tz)
    s = pd.Series(df[price_col].astype(float).to_numpy(), index=pd.DatetimeIndex(ts), name="price")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s.resample(f"{SLOT_MINUTES}min").mean().ffill(limit=4)
    if s.isna().any():
        raise ValueError("Price series has gaps longer than 2 hours after resampling.")
    return s
