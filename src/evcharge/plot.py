"""Matplotlib chart of a plan: prices on top, stacked charging power below."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from .pipeline import PlanResult  # noqa: E402

_COLORS = ["#2a6fdb", "#e07b39", "#3aa676", "#b54fc9", "#d64550"]


def plot_result(result: PlanResult, path: str | Path, title: str | None = None) -> Path:
    fc = result.forecast
    idx = fc.index
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [1.1, 1]})

    qcols = sorted(c for c in fc.columns if c.startswith("q"))
    if len(qcols) >= 2:
        ax1.fill_between(idx, fc[qcols[0]], fc[qcols[-1]], step="post", alpha=0.18,
                         color="#2a6fdb", linewidth=0,
                         label=f"forecast {qcols[0][1:]}–{qcols[-1][1:]}% band")
    ax1.step(idx, fc["mean"], where="post", color="#2a6fdb", lw=1.8, label="forecast (mean)")
    if result.realised is not None:
        ax1.step(idx, result.realised, where="post", color="#222", lw=1.2, ls="--",
                 label="realised")
    ax1.set_ylabel("price / kWh")
    ax1.legend(loc="upper center", fontsize=8, frameon=False, ncol=3)
    ax1.grid(alpha=0.25)

    bottom = None
    power = result.plan.power_kw
    for k, col in enumerate(power.columns):
        ax2.bar(power.index, power[col], width=1 / 48, align="edge", bottom=bottom,
                color=_COLORS[k % len(_COLORS)], label=f"{col} (optimised)")
        bottom = power[col] if bottom is None else bottom + power[col]
    base_total = result.baseline.power_kw.sum(axis=1)
    ax2.step(base_total.index, base_total, where="post", color="#999", lw=1.2,
             label="charge-immediately total")
    ax2.set_ylabel("charging power (kW)")
    ax2.legend(loc="upper left", fontsize=8, frameon=False)
    ax2.grid(alpha=0.25)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M", tz=idx.tz))
    fig.autofmt_xdate()

    rep = result.report()
    subtitle = (f"immediate {rep['immediate_cost']:.0f}  →  optimised {rep['forecast_plan_cost']:.0f}"
                f"  ({rep['savings_pct']:.0f}% cheaper)")
    if "oracle_cost" in rep:
        subtitle += f"  ·  perfect foresight {rep['oracle_cost']:.0f}"
    fig.suptitle(title or "EV charging plan", fontsize=13, x=0.01, ha="left")
    ax1.set_title(subtitle, fontsize=9, loc="left", color="#555")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
