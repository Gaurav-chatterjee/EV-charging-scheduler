import numpy as np
import pandas as pd
import pytest

from evcharge import Vehicle, charge_immediately, optimise

TZ = "Asia/Tokyo"


def prices_from(values, start="2026-03-01 18:00"):
    idx = pd.date_range(pd.Timestamp(start, tz=TZ), periods=len(values), freq="30min")
    return pd.Series(values, index=idx, name="price", dtype=float)


def ev(name="ev", **kw):
    base = dict(capacity_kwh=40, soc_start=0.5, soc_target=0.8,
                arrival=pd.Timestamp("2026-03-01 18:00", tz=TZ),
                departure=pd.Timestamp("2026-03-02 06:00", tz=TZ),
                max_power_kw=6.0, efficiency=1.0)
    base.update(kw)
    return Vehicle(name, **base)


@pytest.fixture
def valley():
    # 24 slots, expensive evening, cheap in the middle of the night.
    return prices_from([30, 28, 25, 20, 15, 12, 10, 8, 5, 4, 3, 3, 4, 5, 7, 9,
                        12, 15, 18, 20, 22, 25, 28, 30])


@pytest.mark.parametrize("solver", ["lp", "cpsat"])
def test_meets_target_and_picks_cheapest_slots(valley, solver):
    v = ev()  # needs 12 kWh = 4 slots at 6 kW
    plan = optimise(valley, [v], solver=solver)
    summ = plan.summary()
    assert summ.loc["ev", "final_soc"] == pytest.approx(0.8, abs=1e-3)
    assert summ.loc["ev", "shortfall_kwh"] == pytest.approx(0.0, abs=1e-6)
    charged = plan.power_kw["ev"] > 0
    # The 4 cheapest slots are the prices 3, 3, 4, 4.
    assert sorted(valley[charged].tolist()) == [3, 3, 4, 4]
    assert plan.cost() == pytest.approx(3 * 3 * 2 + 3 * 4 * 2)


def test_lp_matches_brute_force_cost(valley):
    v = ev(soc_target=0.9)  # 16 kWh: 5 full slots + 1 kWh
    plan = optimise(valley, [v], solver="lp")
    sorted_prices = np.sort(valley.to_numpy())
    expected = 3 * sorted_prices[:5].sum() + 1 * sorted_prices[5]
    assert plan.cost() == pytest.approx(expected)


def test_respects_window(valley):
    v = ev(arrival=valley.index[0], departure=valley.index[6])  # only expensive slots
    plan = optimise(valley, [v])
    assert (plan.power_kw["ev"].iloc[6:] == 0).all()
    assert plan.summary().loc["ev", "final_soc"] == pytest.approx(0.8, abs=1e-6)


def test_site_limit_shared_between_cars(valley):
    cars = [ev("a"), ev("b")]
    plan = optimise(valley, cars, site_limit_kw=7.0)
    assert (plan.power_kw.sum(axis=1) <= 7.0 + 1e-6).all()
    assert (plan.summary()["shortfall_kwh"] < 1e-6).all()


def test_infeasible_target_reports_shortfall(valley):
    v = ev(soc_start=0.0, soc_target=1.0, departure=valley.index[2])  # 2 slots only
    plan = optimise(valley, [v])
    assert plan.shortfall_kwh["ev"] == pytest.approx(40 - 2 * 3.0)
    assert plan.power_kw["ev"].iloc[:2].tolist() == [6.0, 6.0]


def test_efficiency_increases_grid_energy(valley):
    v = ev(efficiency=0.8)
    plan = optimise(valley, [v])
    assert plan.energy_kwh["ev"].sum() == pytest.approx(12 / 0.8)


def test_never_overfills(valley):
    v = ev(soc_start=0.95, soc_target=0.95)
    plan = optimise(valley, [v])
    assert plan.energy_kwh["ev"].sum() == pytest.approx(0.0, abs=1e-9)


def test_cpsat_discrete_levels(valley):
    v = ev(power_levels_kw=(0, 3.5, 7.0), max_power_kw=7.0)
    plan = optimise(valley, [v], solver="cpsat")
    used = set(np.round(plan.power_kw["ev"].unique(), 6))
    assert used <= {0.0, 3.5, 7.0}
    assert plan.summary().loc["ev", "final_soc"] >= 0.8 - 1e-9


def test_cpsat_session_constraints():
    # Alternating prices tempt the solver to switch on/off every slot.
    p = prices_from([1, 9] * 12)
    v = ev(soc_start=0.5, soc_target=0.8)  # needs 4 slots
    free = optimise(p, [v], solver="cpsat")
    on = (free.power_kw["ev"] > 0).astype(int)
    assert (on.diff().fillna(on.iloc[0]) == 1).sum() == 4  # 4 separate sessions

    tidy = optimise(p, [v], solver="cpsat", min_session_slots=2, max_sessions=1)
    on = (tidy.power_kw["ev"] > 0).astype(int)
    assert (on.diff().fillna(on.iloc[0]) == 1).sum() == 1
    assert tidy.summary().loc["ev", "final_soc"] >= 0.8 - 1e-9
    assert tidy.cost() >= free.cost()


def test_smart_beats_immediate(valley):
    cars = [ev("a"), ev("b", soc_start=0.2)]
    smart = optimise(valley, cars, site_limit_kw=9)
    dumb = charge_immediately(valley, cars, site_limit_kw=9)
    assert smart.cost() < dumb.cost()
    assert np.allclose(smart.energy_kwh.sum(), dumb.energy_kwh.sum())


def test_input_validation(valley):
    with pytest.raises(ValueError):
        Vehicle("x", 40, 0.5, 1.2, valley.index[0], valley.index[3])
    with pytest.raises(ValueError):
        optimise(valley, [ev("a"), ev("a")])
    with pytest.raises(ValueError):
        optimise(valley, [ev()], min_session_slots=2)  # LP can't do sessions
    late = ev(arrival=valley.index[-1] + pd.Timedelta(hours=5),
              departure=valley.index[-1] + pd.Timedelta(hours=8))
    with pytest.raises(ValueError):
        optimise(valley, [late])
