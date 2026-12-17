"""Plan one overnight charge from the bundled sample prices.

    python examples/quickstart.py
"""

from pathlib import Path

import pandas as pd

from evcharge import Vehicle, load_prices, plan_charging

here = Path(__file__).parent
prices = load_prices(here / "prices_sample.csv")
start = pd.Timestamp("2026-03-10 19:00", tz="Asia/Tokyo")

car = Vehicle(
    "my-ev", capacity_kwh=60, soc_start=0.25, soc_target=0.8,
    arrival=start, departure=start + pd.Timedelta(hours=12, minutes=30),
    max_power_kw=6.0,
)

result = plan_charging(
    prices[prices.index < start], [car], start=start, horizon=25,
    realised=prices[prices.index >= start].iloc[:25],
)
print(result.plan.to_frame().round(2).to_string())
print(result.report())
