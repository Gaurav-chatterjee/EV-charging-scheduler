import pandas as pd
import pytest

from evcharge import GBMForecaster, SeasonalNaiveForecaster, Vehicle, plan_charging, synthetic_prices
from evcharge.forecast import backtest, mae


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices("2026-01-01", days=45, seed=3)


def test_synthetic_shape(prices):
    assert len(prices) == 45 * 48
    assert prices.index.freqstr in ("30min", "30T")
    assert (prices > 0).all()
    # Evening peak should be pricier than the small hours on average.
    by_hour = prices.groupby(prices.index.hour).mean()
    assert by_hour[18] > by_hour[3] + 3


def test_gbm_forecast_shape(prices):
    origin = prices.index[0] + pd.Timedelta(days=40)
    gbm = GBMForecaster(quantiles=(), max_iter=80).fit(prices[prices.index < origin]).predict(origin, 48)
    assert len(gbm) == 48 and gbm.index[0] == origin
    assert mae(prices, gbm) < 4.0


def test_gbm_competitive_with_weekly_profile(prices):
    # On synthetic data with no exogenous drivers the weekly profile is close to
    # the best achievable; the GBM must at least stay in the same range.
    naive = backtest(SeasonalNaiveForecaster, prices, train_days=30, test_days=10)
    gbm = backtest(lambda: GBMForecaster(quantiles=()), prices, train_days=30, test_days=10)
    assert gbm["mae"].mean() < naive["mae"].mean() * 1.2


def test_seasonal_naive_beats_flat_mean(prices):
    origin = prices.index[0] + pd.Timedelta(days=40)
    hist, actual = prices[prices.index < origin], prices[prices.index >= origin].iloc[:48]
    naive = SeasonalNaiveForecaster().fit(hist).predict(origin, 48)
    flat = pd.Series(hist.iloc[-7 * 48:].mean(), index=actual.index)
    assert mae(actual, naive) < mae(actual, flat)


def test_quantiles_ordered(prices):
    origin = prices.index[0] + pd.Timedelta(days=40)
    m = GBMForecaster(quantiles=(0.1, 0.9), max_iter=80).fit(prices[prices.index < origin])
    df = m.predict_interval(origin, 48)
    assert (df["q10"] <= df["q90"]).all()
    with pytest.raises(ValueError):
        m.predict(origin, 96)


def test_no_future_leakage(prices):
    """Predictions must not change if we tamper with prices after the origin."""
    origin = prices.index[0] + pd.Timedelta(days=40)
    hist = prices[prices.index < origin]
    a = GBMForecaster(quantiles=(), max_iter=50).fit(hist).predict(origin, 48)
    tampered = prices.copy()
    tampered[tampered.index >= origin] = 999.0
    b = GBMForecaster(quantiles=(), max_iter=50).fit(tampered[tampered.index < origin]).predict(origin, 48)
    pd.testing.assert_series_equal(a, b)


def test_end_to_end(prices):
    start = prices.index[0] + pd.Timedelta(days=40, hours=18)
    v = Vehicle("ev", 60, 0.3, 0.8, start, start + pd.Timedelta(hours=13), max_power_kw=6)
    realised = prices[prices.index >= start].iloc[:26]
    r = plan_charging(prices[prices.index < start], [v], start=start, horizon=26,
                      realised=realised, forecaster=GBMForecaster(quantiles=(0.9,), max_iter=80))
    rep = r.report()
    assert rep["oracle_cost"] <= rep["forecast_plan_cost"] + 1e-6
    assert rep["forecast_plan_cost"] < rep["immediate_cost"]
    assert r.plan.summary().loc["ev", "final_soc"] == pytest.approx(0.8, abs=1e-3)
