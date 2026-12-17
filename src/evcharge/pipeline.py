"""End-to-end: forecast tomorrow's prices, plan charging, and score the plan.

The scoring compares three plans on the *realised* prices:

* ``immediate``  – plug in and charge at full power (what most cars do),
* ``forecast``   – optimised against the forecast (what you can actually run),
* ``oracle``     – optimised against realised prices (perfect foresight, an
  upper bound on what any forecaster could achieve).

``forecast_capture`` = share of the oracle's savings the forecast plan
achieves, which is the metric that matters for a scheduler — far more than
forecast MAE.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from .data import SLOT_MINUTES
from .forecast import GBMForecaster
from .optimizer import ChargingPlan, Vehicle, charge_immediately, optimise


@dataclass
class PlanResult:
    forecast: pd.DataFrame        # mean + quantile columns
    plan: ChargingPlan            # optimised on the chosen forecast curve
    baseline: ChargingPlan        # charge immediately
    oracle: ChargingPlan | None   # optimised on realised prices, if available
    realised: pd.Series | None

    def report(self) -> dict:
        prices = self.realised if self.realised is not None else self.plan.prices
        out = {
            "immediate_cost": round(self.baseline.cost(prices), 2),
            "forecast_plan_cost": round(self.plan.cost(prices), 2),
            "priced_on": "realised" if self.realised is not None else "forecast",
        }
        out["savings"] = round(out["immediate_cost"] - out["forecast_plan_cost"], 2)
        out["savings_pct"] = round(100 * out["savings"] / out["immediate_cost"], 1) \
            if out["immediate_cost"] > 0 else 0.0
        if self.oracle is not None:
            out["oracle_cost"] = round(self.oracle.cost(prices), 2)
            best = out["immediate_cost"] - out["oracle_cost"]
            out["forecast_capture_pct"] = round(100 * out["savings"] / best, 1) if best > 1e-9 else 100.0
        return out


def plan_charging(
    history: pd.Series,
    vehicles: Sequence[Vehicle],
    *,
    start: pd.Timestamp | None = None,
    horizon: int | None = None,
    realised: pd.Series | None = None,
    risk: Literal["mean", "p90"] = "mean",
    forecaster: GBMForecaster | None = None,
    **optimise_kwargs,
) -> PlanResult:
    """Forecast prices from ``history`` and build the cheapest plan.

    Parameters
    ----------
    history:
        Half-hourly prices up to (not including) ``start``.
    vehicles:
        Sessions to plan.
    start, horizon:
        Forecast window. Defaults to the slot after ``history`` ends and long
        enough to cover the latest departure.
    realised:
        Actual prices for the window, if known (backtesting). Enables the
        oracle comparison.
    risk:
        ``"mean"`` plans on the expected price; ``"p90"`` on the 90th percentile,
        which steers charging away from slots that *might* spike.
    forecaster:
        A pre-configured (unfitted) forecaster. Defaults to :class:`GBMForecaster`.
    **optimise_kwargs:
        Passed to :func:`evcharge.optimizer.optimise` (``solver``, ``site_limit_kw``...).
    """
    if start is None:
        start = history.index[-1] + pd.Timedelta(minutes=SLOT_MINUTES)
    if horizon is None:
        last = max(v.departure for v in vehicles)
        horizon = int((last - start) / pd.Timedelta(minutes=SLOT_MINUTES))
        horizon = max(1, horizon)

    model = forecaster or GBMForecaster(horizon=max(horizon, 48))
    model.fit(history[history.index < start])
    fc = model.predict_interval(start, horizon)

    curve = fc["mean"] if risk == "mean" else fc[[c for c in fc.columns if c.startswith("q")][-1]]
    curve = curve.rename("price")

    plan = optimise(curve, vehicles, **optimise_kwargs)
    site_limit = optimise_kwargs.get("site_limit_kw")
    baseline = charge_immediately(curve, vehicles, site_limit_kw=site_limit)

    oracle = None
    if realised is not None:
        realised = realised.reindex(curve.index)
        if realised.isna().any():
            raise ValueError("Realised prices do not cover the planning window.")
        oracle = optimise(realised.rename("price"), vehicles, **optimise_kwargs)
    return PlanResult(fc, plan, baseline, oracle, realised)
