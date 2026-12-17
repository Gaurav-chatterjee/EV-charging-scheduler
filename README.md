# EV-charging-scheduler

Forecast tomorrow's electricity prices, then solve for the cheapest way to charge one or more EVs before they leave, using [Google OR-Tools](https://developers.google.com/optimization).

![Example plan](docs/demo_lp_plan.png)

*Two cars on a shared 7.4 kW home connection. Top: forecast (with 10–90% band) vs. realised half-hourly prices. Bottom: the optimised plan pushes charging into the overnight trough instead of starting the moment the cars are plugged in.*

## What it does

1. **Forecast:** builds a day-ahead price curve at 30-minute resolution (JEPX-style settlement periods) from price history, with quantile bands.
2. **Optimise:** chooses how many kW each car draws in every slot so that each car reaches its target state of charge by departure, without breaking charger, battery or site-connection limits, at the lowest total cost.
3. **Evaluate:** prices the plan on the *realised* prices and compares it with "charge immediately" and with a perfect-foresight oracle.

## Results on synthetic data

`evcharge backtest --days 21`: one 60 kWh car charging from 30% to 80% on a 6 kW charger, plugged in 18:30 and leaving 07:30, every night for three weeks:

| Strategy | Cost | vs. immediate |
|---|---:|---:|
| Charge immediately | 10,641 | n/a |
| **Forecast + OR-Tools** | **7,069** | **−33.6%** |
| Perfect foresight (oracle) | 6,914 | −35.0% |

The forecast-driven plan gets **95.8% of the savings that are possible at all**. For a scheduler, that capture rate matters more than forecast MAE: the optimiser only needs to rank the slots correctly, not predict each price exactly.

## Install

```bash
git clone https://github.com/Gaurav-chatterjee/EV-charging-scheduler.git
cd EV-charging-scheduler
pip install -e ".[dev]"
```

Python 3.10+. Dependencies: `ortools`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`.

## Quick start

```bash
evcharge demo                       # 2 cars, continuous power (LP)
evcharge demo --solver cpsat        # discrete 0/3/6 kW levels, max 2 sessions per car
evcharge demo --risk p90            # plan on the 90th-percentile forecast (risk-averse)
evcharge backtest --days 21         # forecast accuracy + savings over many nights

# your own prices (CSV with timestamp,price columns)
evcharge plan --prices examples/prices_sample.csv \
  --arrive "2026-03-10 19:00" --depart "2026-03-11 07:30" \
  --capacity 60 --soc 0.25 --target 0.8 --power 6
```

Each run writes `<prefix>_schedule.csv` (slot-by-slot kW per car) and `<prefix>_plan.png`.

From Python:

```python
import pandas as pd
from evcharge import Vehicle, plan_charging, load_prices

prices = load_prices("examples/prices_sample.csv")
start = pd.Timestamp("2026-03-10 19:00", tz="Asia/Tokyo")

car = Vehicle("my-ev", capacity_kwh=60, soc_start=0.25, soc_target=0.8,
              arrival=start, departure=start + pd.Timedelta(hours=12, minutes=30),
              max_power_kw=6.0)

result = plan_charging(prices[prices.index < start], [car], start=start, horizon=25)
print(result.plan.to_frame())        # price + kW per slot
print(result.report())               # cost vs. charging immediately
```

## How the optimisation works

Decision variable: $p_{v,t}$, the grid power for vehicle $v$ in slot $t$ (Δt = 0.5 h).

$$
\min \sum_{v,t} \pi_t \, p_{v,t} \, \Delta t \;+\; M \sum_v s_v
$$

subject to

| Constraint | Meaning |
|---|---|
| $0 \le p_{v,t} \le P_v \cdot \mathbb{1}[t \in \text{window}_v]$ | charger limit, only while plugged in |
| $\eta_v \sum_t p_{v,t}\Delta t + s_v \ge E_v^{\text{need}}$ | reach target SoC (with charging losses) |
| $\eta_v \sum_t p_{v,t}\Delta t \le E_v^{\text{headroom}}$ | never overfill the battery |
| $\sum_v p_{v,t} \le P^{\text{site}}$ | shared grid-connection limit |

$s_v$ is a shortfall slack with a large penalty $M$. If the target can't be reached (not enough time or power), you still get the best possible plan and the missing kWh are reported, instead of the solver just declaring the problem infeasible.

Two back-ends:

- **`lp`** uses GLOP, a linear programme with continuous power. It is exact and solves in milliseconds, which suits chargers that modulate smoothly.
- **`cpsat`** uses CP-SAT with discrete power levels (e.g. a 0/3/6 kW wall box). It adds **minimum session length** and **maximum number of sessions** constraints, so the relay doesn't toggle every half hour. Expect the discrete plan to cost somewhat more than the LP plan; the demo shows how much.

## Forecasting

- `SeasonalNaiveForecaster`: the average of the same half-hour slot over the last 7 known days. It's a strong, transparent baseline.
- `GBMForecaster`: shallow gradient-boosted trees that learn a *correction* on top of that weekly profile from calendar and lag features. It also fits **quantile models** (10% / 90% by default), so the planner can use `risk="p90"` to avoid slots that might spike.

All lags are at least one horizon old, so one model produces the whole day-ahead curve with no recursive error build-up, and there is a test that checks no future data leaks into a forecast.

An honest note: on the bundled synthetic prices, which have no exogenous drivers, the GBM point forecast is roughly as accurate as the weekly profile (MAE ~1.4–1.5 per kWh for both). The GBM is the place to add real signals: system demand forecasts, temperature, and solar/wind output for your area. Add those columns in `forecast.make_features`.

## Using real market data

`load_prices()` reads any CSV with a timestamp and a price column, localises it to `Asia/Tokyo` by default, and resamples it to the 30-minute grid. JEPX publishes historical spot prices per area. Export the area you're in (e.g. Tokyo) to `timestamp,price` and pass it to `evcharge plan --prices ...`. Prices are treated as cost per kWh. Add your retail tariff's per-kWh adders if you want absolute bills rather than relative savings.

## Project layout

```
src/evcharge/
  data.py        synthetic JEPX-like prices, CSV loader
  forecast.py    seasonal-naive + GBM (quantile) forecasters, backtest
  optimizer.py   Vehicle, LP (GLOP) and CP-SAT solvers, charge-immediately baseline
  pipeline.py    forecast → optimise → score against realised prices / oracle
  plot.py        chart of prices and the plan
  cli.py         `evcharge demo | plan | backtest`
tests/           optimiser correctness (brute-force checks, limits, shortfall), forecasting, end-to-end
```

```bash
pytest -q
```

## Ideas for extension

- Vehicle-to-grid (allow negative power with a degradation cost)
- Rolling-horizon re-planning when a new day-ahead auction clears
- Solar self-consumption: add a household PV forecast and a net-load term
- Carbon-aware mode: optimise against grid CO₂ intensity instead of (or alongside) price

## License

MIT
