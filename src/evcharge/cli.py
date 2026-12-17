"""Command-line interface.

    evcharge demo                         # synthetic data, two cars, chart + CSV
    evcharge plan --prices prices.csv --arrive "2026-03-01 19:00" --depart "2026-03-02 07:30"
    evcharge backtest --days 30           # how much would smart charging have saved?
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .data import load_prices, synthetic_prices
from .forecast import GBMForecaster, SeasonalNaiveForecaster, backtest
from .optimizer import Vehicle
from .pipeline import plan_charging


def _print_report(result, out_prefix: str | None, chart: bool) -> None:
    print("\nPer-vehicle summary (priced on", result.report()["priced_on"], "prices):")
    print(result.plan.summary(result.realised).to_string())
    print("\nResult:")
    print(json.dumps(result.report(), indent=2))
    if out_prefix:
        result.plan.to_frame().to_csv(f"{out_prefix}_schedule.csv")
        print(f"\nSchedule written to {out_prefix}_schedule.csv")
        if chart:
            from .plot import plot_result
            p = plot_result(result, f"{out_prefix}_plan.png")
            print(f"Chart written to {p}")


def cmd_demo(args: argparse.Namespace) -> int:
    prices = synthetic_prices("2026-01-01", days=90, seed=args.seed)
    start = pd.Timestamp("2026-03-20 18:00", tz="Asia/Tokyo")
    vehicles = [
        Vehicle("sedan", capacity_kwh=60, soc_start=0.25, soc_target=0.85,
                arrival="2026-03-20 18:30+09:00", departure="2026-03-21 07:30+09:00",
                max_power_kw=6.0, power_levels_kw=(0, 3, 6)),
        Vehicle("hatchback", capacity_kwh=40, soc_start=0.40, soc_target=0.90,
                arrival="2026-03-20 20:00+09:00", departure="2026-03-21 08:30+09:00",
                max_power_kw=6.0, power_levels_kw=(0, 3, 6)),
    ]
    window = prices[(prices.index >= start)].iloc[:30]
    result = plan_charging(prices[prices.index < start], vehicles, start=start, horizon=30,
                           realised=window, solver=args.solver, site_limit_kw=args.site_limit,
                           risk=args.risk,
                           **({"min_session_slots": 2, "max_sessions": 2}
                              if args.solver == "cpsat" else {}))
    print("Demo: 2 cars on a shared 7.4 kW home connection, Tokyo-style half-hourly prices")
    _print_report(result, args.out, chart=not args.no_chart)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    prices = load_prices(args.prices, tz=args.tz)
    arrive = pd.Timestamp(args.arrive, tz=args.tz)
    depart = pd.Timestamp(args.depart, tz=args.tz)
    history = prices[prices.index < arrive.floor("30min")]
    realised = prices[(prices.index >= arrive.floor("30min")) & (prices.index < depart)]
    v = Vehicle("ev", capacity_kwh=args.capacity, soc_start=args.soc, soc_target=args.target,
                arrival=arrive, departure=depart, max_power_kw=args.power,
                efficiency=args.efficiency)
    horizon = int((depart - arrive.floor("30min")) / pd.Timedelta("30min"))
    result = plan_charging(history, [v], start=arrive.floor("30min"), horizon=horizon,
                           realised=realised if len(realised) == horizon else None,
                           solver=args.solver, risk=args.risk)
    _print_report(result, args.out, chart=not args.no_chart)
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    prices = synthetic_prices("2026-01-01", days=60 + args.days + 2, seed=args.seed)
    print("Forecast accuracy (rolling day-ahead, MAE per kWh):")
    naive = backtest(SeasonalNaiveForecaster, prices, train_days=60, test_days=args.days)
    gbm = backtest(lambda: GBMForecaster(quantiles=()), prices, train_days=60, test_days=args.days)
    print(f"  seasonal naive : {naive['mae'].mean():.3f}")
    print(f"  gradient boost : {gbm['mae'].mean():.3f}")

    rows = []
    for d in range(args.days):
        day = prices.index[0].normalize() + pd.Timedelta(days=60 + d)
        start = day + pd.Timedelta(hours=18)
        v = Vehicle("ev", 60, 0.3, 0.8, start + pd.Timedelta(minutes=30),
                    start + pd.Timedelta(hours=13, minutes=30), max_power_kw=6.0)
        realised = prices[prices.index >= start].iloc[:27]
        r = plan_charging(prices[prices.index < start], [v], start=start, horizon=27,
                          realised=realised, forecaster=GBMForecaster(quantiles=(0.9,)))
        rows.append(r.report())
    df = pd.DataFrame(rows)
    print(f"\nOvernight charging over {args.days} nights (60 kWh car, 30%→80%, 6 kW):")
    print(f"  charge immediately : {df.immediate_cost.sum():8.0f}")
    print(f"  forecast-optimised : {df.forecast_plan_cost.sum():8.0f}"
          f"   ({100 * (1 - df.forecast_plan_cost.sum() / df.immediate_cost.sum()):.1f}% saved)")
    print(f"  perfect foresight  : {df.oracle_cost.sum():8.0f}")
    capture = (df.immediate_cost.sum() - df.forecast_plan_cost.sum()) / \
              (df.immediate_cost.sum() - df.oracle_cost.sum())
    print(f"  forecast captures {100 * capture:.1f}% of the achievable savings")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evcharge", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--solver", choices=["lp", "cpsat"], default="lp")
        sp.add_argument("--risk", choices=["mean", "p90"], default="mean",
                        help="plan on the mean forecast or the risk-averse 90th percentile")
        sp.add_argument("--out", default="evcharge", help="output file prefix ('' to skip)")
        sp.add_argument("--no-chart", action="store_true")

    d = sub.add_parser("demo", help="run on synthetic data")
    common(d)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--site-limit", type=float, default=7.4, help="shared connection limit, kW")
    d.set_defaults(func=cmd_demo)

    pl = sub.add_parser("plan", help="plan one car from a price CSV")
    common(pl)
    pl.add_argument("--prices", required=True, help="CSV with timestamp,price columns")
    pl.add_argument("--arrive", required=True)
    pl.add_argument("--depart", required=True)
    pl.add_argument("--capacity", type=float, default=60.0, help="battery kWh")
    pl.add_argument("--soc", type=float, default=0.3, help="SoC at plug-in (0-1)")
    pl.add_argument("--target", type=float, default=0.8, help="SoC needed at departure (0-1)")
    pl.add_argument("--power", type=float, default=6.0, help="charger kW")
    pl.add_argument("--efficiency", type=float, default=0.92)
    pl.add_argument("--tz", default="Asia/Tokyo")
    pl.set_defaults(func=cmd_plan)

    b = sub.add_parser("backtest", help="forecast accuracy and savings over many nights")
    b.add_argument("--days", type=int, default=21)
    b.add_argument("--seed", type=int, default=7)
    b.set_defaults(func=cmd_backtest)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
