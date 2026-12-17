"""evcharge — forecast electricity prices and find the cheapest EV charging plan."""

from .data import load_prices, synthetic_prices
from .forecast import GBMForecaster, SeasonalNaiveForecaster, backtest
from .optimizer import ChargingPlan, Vehicle, charge_immediately, optimise
from .pipeline import PlanResult, plan_charging

__all__ = [
    "ChargingPlan",
    "GBMForecaster",
    "PlanResult",
    "SeasonalNaiveForecaster",
    "Vehicle",
    "backtest",
    "charge_immediately",
    "load_prices",
    "optimise",
    "plan_charging",
    "synthetic_prices",
]

__version__ = "0.1.0"
