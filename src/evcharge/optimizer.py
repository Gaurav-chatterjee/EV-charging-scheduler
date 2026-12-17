"""Cheapest-charging-plan optimisation with Google OR-Tools.

Given a (forecast) price curve and one or more vehicles, decide how much
power each vehicle draws in every 30-minute slot so that

* each vehicle reaches its target state of charge before it leaves,
* no vehicle exceeds its charger's power limit or its battery capacity,
* the site's total draw stays under the grid-connection limit,

while minimising the total electricity cost.

Two solver back-ends:

``"lp"``     Continuous power, solved as a linear programme with GLOP.
             Exact and very fast; right for chargers that modulate smoothly.

``"cpsat"``  Discrete power levels (e.g. a 0 / 3 / 6 kW wall box), solved as an
             integer programme with CP-SAT. Supports a minimum number of
             contiguous slots per charging session and a cap on the number of
             sessions, which avoids relays clicking on and off all night.

If a target can't be met (too little time or power) the shortfall is
allowed but penalised heavily, so the solver still returns the best possible
plan and reports how much energy is missing, instead of just failing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model

from .data import SLOT_MINUTES

DT_H = SLOT_MINUTES / 60.0  # slot length in hours
SHORTFALL_PENALTY = 1_000.0  # cost per missing kWh; far above any real price


@dataclass
class Vehicle:
    """One EV session.

    Attributes
    ----------
    name:
        Identifier used in outputs.
    capacity_kwh:
        Usable battery capacity.
    soc_start, soc_target:
        State of charge at plug-in and required at departure, as fractions 0-1.
    arrival, departure:
        Plug-in and unplug times. Charging is allowed in slots that start at
        or after ``arrival`` and end at or before ``departure``.
    max_power_kw:
        Charger / on-board charger limit (AC side).
    efficiency:
        Grid-to-battery efficiency (energy into the battery per kWh drawn).
    power_levels_kw:
        Allowed discrete power levels for the ``"cpsat"`` solver. Defaults to
        ``(0, max_power_kw)``, i.e. on/off charging.
    """

    name: str
    capacity_kwh: float
    soc_start: float
    soc_target: float
    arrival: pd.Timestamp
    departure: pd.Timestamp
    max_power_kw: float = 6.0
    efficiency: float = 0.92
    power_levels_kw: Sequence[float] | None = None

    def __post_init__(self) -> None:
        self.arrival = pd.Timestamp(self.arrival)
        self.departure = pd.Timestamp(self.departure)
        if not 0 <= self.soc_start <= 1 or not 0 <= self.soc_target <= 1:
            raise ValueError("SoC values must be between 0 and 1.")
        if self.departure <= self.arrival:
            raise ValueError(f"{self.name}: departure must be after arrival.")
        if self.max_power_kw <= 0 or self.capacity_kwh <= 0:
            raise ValueError(f"{self.name}: power and capacity must be positive.")
        if not 0 < self.efficiency <= 1:
            raise ValueError(f"{self.name}: efficiency must be in (0, 1].")
        if self.power_levels_kw is None:
            self.power_levels_kw = (0.0, self.max_power_kw)
        levels = sorted(set(float(p) for p in self.power_levels_kw) | {0.0})
        if max(levels) > self.max_power_kw + 1e-9:
            raise ValueError(f"{self.name}: a power level exceeds max_power_kw.")
        self.power_levels_kw = tuple(levels)

    @property
    def energy_needed_kwh(self) -> float:
        """Energy that must go *into the battery* (before efficiency losses)."""
        return max(0.0, (self.soc_target - self.soc_start) * self.capacity_kwh)

    @property
    def headroom_kwh(self) -> float:
        return (1.0 - self.soc_start) * self.capacity_kwh


@dataclass
class ChargingPlan:
    """Result of an optimisation run."""

    power_kw: pd.DataFrame          # index: slot start, columns: vehicle names
    prices: pd.Series               # price curve the plan was optimised against
    vehicles: list[Vehicle]
    status: str
    solver: str
    shortfall_kwh: dict[str, float] = field(default_factory=dict)

    @property
    def energy_kwh(self) -> pd.DataFrame:
        """Grid energy drawn per slot and vehicle."""
        return self.power_kw * DT_H

    def cost(self, prices: pd.Series | None = None) -> float:
        """Total cost of the plan, against its own prices or another curve.

        Pass the *realised* prices to see what a forecast-based plan actually costs.
        """
        p = self.prices if prices is None else prices.reindex(self.power_kw.index)
        if p.isna().any():
            raise ValueError("Price curve does not cover every slot in the plan.")
        return float((self.energy_kwh.sum(axis=1) * p).sum())

    def soc(self) -> pd.DataFrame:
        """State of charge at the *end* of each slot, per vehicle."""
        out = {}
        for v in self.vehicles:
            added = (self.energy_kwh[v.name] * v.efficiency).cumsum()
            out[v.name] = v.soc_start + added / v.capacity_kwh
        return pd.DataFrame(out)

    def summary(self, realised_prices: pd.Series | None = None) -> pd.DataFrame:
        rows = []
        soc = self.soc()
        for v in self.vehicles:
            e = self.energy_kwh[v.name]
            p = self.prices if realised_prices is None else realised_prices.reindex(e.index)
            kwh = float(e.sum())
            cost = float((e * p).sum())
            rows.append({
                "vehicle": v.name,
                "grid_kwh": round(kwh, 3),
                "cost": round(cost, 2),
                "avg_price": round(cost / kwh, 2) if kwh > 0 else np.nan,
                "final_soc": round(float(soc[v.name].iloc[-1]), 4),
                "target_soc": v.soc_target,
                "shortfall_kwh": round(self.shortfall_kwh.get(v.name, 0.0), 3),
            })
        return pd.DataFrame(rows).set_index("vehicle")

    def to_frame(self) -> pd.DataFrame:
        """Long-form schedule, handy for CSV export."""
        df = self.power_kw.copy()
        df.columns = [f"{c}_kw" for c in df.columns]
        df.insert(0, "price", self.prices)
        df["total_kw"] = self.power_kw.sum(axis=1)
        return df


def _slot_window(index: pd.DatetimeIndex, v: Vehicle) -> np.ndarray:
    """Boolean mask of slots the vehicle can charge in."""
    starts = index
    ends = index + pd.Timedelta(minutes=SLOT_MINUTES)
    return np.asarray((starts >= v.arrival) & (ends <= v.departure))


def _check_inputs(prices: pd.Series, vehicles: Sequence[Vehicle]) -> None:
    if len(vehicles) == 0:
        raise ValueError("Provide at least one vehicle.")
    names = [v.name for v in vehicles]
    if len(set(names)) != len(names):
        raise ValueError("Vehicle names must be unique.")
    if prices.isna().any():
        raise ValueError("Price curve contains NaNs.")
    for v in vehicles:
        if not _slot_window(prices.index, v).any():
            raise ValueError(f"{v.name}: price curve has no slot inside its plug-in window.")


def optimise(
    prices: pd.Series,
    vehicles: Sequence[Vehicle],
    *,
    site_limit_kw: float | None = None,
    solver: Literal["lp", "cpsat"] = "lp",
    min_session_slots: int = 1,
    max_sessions: int | None = None,
    time_limit_s: float = 10.0,
) -> ChargingPlan:
    """Find the cheapest charging plan.

    Parameters
    ----------
    prices:
        Price per kWh for each 30-minute slot (forecast or known).
    vehicles:
        Sessions to schedule.
    site_limit_kw:
        Optional cap on the combined draw of all vehicles in any slot.
    solver:
        ``"lp"`` (continuous power, GLOP) or ``"cpsat"`` (discrete levels).
    min_session_slots, max_sessions:
        ``"cpsat"`` only. Minimum contiguous slots once charging starts, and the
        maximum number of separate charging sessions per vehicle.
    time_limit_s:
        Solver time limit.
    """
    _check_inputs(prices, vehicles)
    if solver == "lp":
        if min_session_slots != 1 or max_sessions is not None:
            raise ValueError("Session constraints need solver='cpsat'.")
        return _solve_lp(prices, list(vehicles), site_limit_kw, time_limit_s)
    if solver == "cpsat":
        return _solve_cpsat(prices, list(vehicles), site_limit_kw,
                            min_session_slots, max_sessions, time_limit_s)
    raise ValueError(f"Unknown solver {solver!r}; use 'lp' or 'cpsat'.")


# --------------------------------------------------------------------------- LP

def _solve_lp(prices: pd.Series, vehicles: list[Vehicle], site_limit_kw: float | None,
              time_limit_s: float) -> ChargingPlan:
    s = pywraplp.Solver.CreateSolver("GLOP")
    if s is None:  # pragma: no cover - GLOP ships with OR-Tools
        raise RuntimeError("GLOP solver unavailable.")
    s.SetTimeLimit(int(time_limit_s * 1000))

    T = len(prices)
    price = prices.to_numpy(dtype=float)
    p: dict[tuple[int, int], pywraplp.Variable] = {}
    short: dict[int, pywraplp.Variable] = {}
    objective = s.Objective()

    for i, v in enumerate(vehicles):
        mask = _slot_window(prices.index, v)
        for t in range(T):
            ub = v.max_power_kw if mask[t] else 0.0
            p[i, t] = s.NumVar(0.0, ub, f"p_{i}_{t}")
            objective.SetCoefficient(p[i, t], price[t] * DT_H)
        short[i] = s.NumVar(0.0, v.energy_needed_kwh, f"short_{i}")
        objective.SetCoefficient(short[i], SHORTFALL_PENALTY)

        delivered = sum(p[i, t] * (DT_H * v.efficiency) for t in range(T))
        s.Add(delivered + short[i] >= v.energy_needed_kwh)  # reach target
        s.Add(delivered <= v.headroom_kwh)                  # don't overfill

    if site_limit_kw is not None:
        for t in range(T):
            s.Add(sum(p[i, t] for i in range(len(vehicles))) <= site_limit_kw)

    objective.SetMinimization()
    status = s.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"LP solver failed with status {status}.")

    power = pd.DataFrame(
        {v.name: [p[i, t].solution_value() for t in range(T)] for i, v in enumerate(vehicles)},
        index=prices.index,
    ).clip(lower=0.0).round(6)
    shortfall = {v.name: float(short[i].solution_value()) for i, v in enumerate(vehicles)}
    return ChargingPlan(power, prices.copy(), vehicles,
                        "OPTIMAL" if status == pywraplp.Solver.OPTIMAL else "FEASIBLE",
                        "lp", shortfall)


# ------------------------------------------------------------------------ CP-SAT

_W = 1000      # kW -> W  (integer power)
_PRICE = 100   # price -> hundredths (integer price)


def _solve_cpsat(prices: pd.Series, vehicles: list[Vehicle], site_limit_kw: float | None,
                 min_session_slots: int, max_sessions: int | None,
                 time_limit_s: float) -> ChargingPlan:
    if min_session_slots < 1:
        raise ValueError("min_session_slots must be >= 1.")
    m = cp_model.CpModel()
    T = len(prices)
    price_i = np.round(prices.to_numpy(dtype=float) * _PRICE).astype(int)

    # Energy into the battery is tracked in watt-hours * 1000 (mWh) for integers:
    # p[W] * 0.5h * eff  ->  scaled by 2*1000 to keep everything integral.
    slot_frac = SLOT_MINUTES / 60.0
    power_w: dict[tuple[int, int], cp_model.IntVar] = {}
    on: dict[tuple[int, int], cp_model.IntVar] = {}
    obj_terms = []
    short_vars: dict[int, cp_model.IntVar] = {}

    for i, v in enumerate(vehicles):
        mask = _slot_window(prices.index, v)
        levels_w = [int(round(l * _W)) for l in v.power_levels_kw]
        eff_milli = int(round(v.efficiency * 1000))
        battery_terms = []
        for t in range(T):
            if not mask[t]:
                power_w[i, t] = m.NewConstant(0)
                on[i, t] = m.NewConstant(0)
                continue
            sel = [m.NewBoolVar(f"sel_{i}_{t}_{k}") for k in range(len(levels_w))]
            m.AddExactlyOne(sel)
            pw = m.NewIntVar(0, max(levels_w), f"pw_{i}_{t}")
            m.Add(pw == sum(l * b for l, b in zip(levels_w, sel, strict=True)))
            power_w[i, t] = pw
            on[i, t] = sel[0].Not()  # level 0 is always first (0 kW)
            obj_terms.append(int(price_i[t]) * pw)
            battery_terms.append(pw)

        # Wh into battery = sum(pw) * slot_frac * eff. Multiply by 1000 / slot_frac.
        need_scaled = int(np.ceil(v.energy_needed_kwh * _W * 1000 / slot_frac))
        head_scaled = int(np.floor(v.headroom_kwh * _W * 1000 / slot_frac))
        delivered = m.NewIntVar(0, max(head_scaled, 0), f"del_{i}")
        if battery_terms:
            m.Add(delivered == eff_milli * sum(battery_terms))
        else:
            m.Add(delivered == 0)
        short = m.NewIntVar(0, need_scaled, f"short_{i}")
        m.Add(delivered + short >= need_scaled)
        # Penalty per scaled unit, converted so it dominates any real price.
        penalty = int(SHORTFALL_PENALTY * _PRICE / 1000) + 1
        obj_terms.append(penalty * short)
        short_vars[i] = short

        # Contiguous sessions: count starts; enforce minimum run length.
        if min_session_slots > 1 or max_sessions is not None:
            starts = []
            for t in range(T):
                if not mask[t]:
                    continue
                st = m.NewBoolVar(f"start_{i}_{t}")
                prev_live = t > 0 and mask[t - 1]
                if prev_live:
                    prev_on = on[i, t - 1]
                    # st == on[t] AND NOT on[t-1]
                    m.AddImplication(st, on[i, t])
                    m.AddImplication(st, prev_on.Not())
                    m.AddBoolOr([on[i, t].Not(), prev_on, st])
                else:
                    # First slot of the window: charging here is always a new session.
                    m.Add(st == 1).OnlyEnforceIf(on[i, t])
                    m.Add(st == 0).OnlyEnforceIf(on[i, t].Not())
                starts.append(st)
                if min_session_slots > 1:
                    last = min(T, t + min_session_slots)
                    window_ok = all(mask[k] for k in range(t, last)) and last - t == min_session_slots
                    if window_ok:
                        for k in range(t + 1, last):
                            m.AddImplication(st, on[i, k])
                    else:
                        # A session starting here could not last long enough.
                        m.Add(st == 0)
            if max_sessions is not None and starts:
                m.Add(sum(starts) <= max_sessions)

    if site_limit_kw is not None:
        cap = int(round(site_limit_kw * _W))
        for t in range(T):
            m.Add(sum(power_w[i, t] for i in range(len(vehicles))) <= cap)

    m.Minimize(sum(obj_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_workers = 4
    status = solver.Solve(m)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT failed: {solver.StatusName(status)}")

    power = pd.DataFrame(
        {v.name: [solver.Value(power_w[i, t]) / _W for t in range(T)]
         for i, v in enumerate(vehicles)},
        index=prices.index,
    )
    shortfall = {}
    for i, v in enumerate(vehicles):
        scaled = solver.Value(short_vars[i])
        shortfall[v.name] = scaled * slot_frac / (_W * 1000)
    return ChargingPlan(power, prices.copy(), vehicles, solver.StatusName(status), "cpsat", shortfall)


# --------------------------------------------------------------------- baselines

def charge_immediately(prices: pd.Series, vehicles: Sequence[Vehicle],
                       site_limit_kw: float | None = None) -> ChargingPlan:
    """"Dumb" charging: plug in and charge at full power until the target is hit.

    With a site limit, power is shared equally among vehicles still charging.
    Used as the baseline when reporting savings.
    """
    _check_inputs(prices, vehicles)
    T = len(prices)
    remaining = {v.name: v.energy_needed_kwh for v in vehicles}
    power = {v.name: np.zeros(T) for v in vehicles}
    masks = {v.name: _slot_window(prices.index, v) for v in vehicles}
    for t in range(T):
        active = [v for v in vehicles if masks[v.name][t] and remaining[v.name] > 1e-9]
        if not active:
            continue
        share = site_limit_kw / len(active) if site_limit_kw else np.inf
        for v in active:
            need_kw = remaining[v.name] / (DT_H * v.efficiency)
            kw = min(v.max_power_kw, share, need_kw)
            power[v.name][t] = kw
            remaining[v.name] -= kw * DT_H * v.efficiency
    df = pd.DataFrame(power, index=prices.index)
    shortfall = {k: max(0.0, r) for k, r in remaining.items()}
    return ChargingPlan(df, prices.copy(), list(vehicles), "HEURISTIC", "immediate", shortfall)
