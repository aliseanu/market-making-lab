"""Calibrate the simulator on the train days and compare simulation with reality.

1. Fit A, k (market A) and A, k, alpha (market B) to probe orders on the TRAIN days.
2. Run the SAME two strategies in the original and in the calibrated markets.
3. Compare with the backtest on the train days and on the validation day, which was not used
   for fitting.
The test day is refused here. It is used once, by scripts/final_test.py.

Writes: reports/calibration.json, reports/sim_vs_reality.md, reports/figures/sim_vs_reality.png,
        reports/figures/fill_probability.png

Usage:
    python scripts/compare_reality.py [--workers 7]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from mmlab.analysis.markout import mean_markouts
from mmlab.analysis.metrics import standard_error
from mmlab.backtest.calibration import PROBE_HALF_SPREADS, fill_probability, fit_fill_rate, price_on_grid, probe_orders, volatility
from mmlab.config import load_data_config
from mmlab.data.cleaning import day_bounds_us
from mmlab.engine.simulator import run_simulation
from mmlab.fairvalue.models import MicropriceModel
from mmlab.markets.informed_flow import InformedFlowMarket
from mmlab.markets.random_flow import RandomFlowMarket
from mmlab.plots import INK, INK_SECONDARY, REFERENCE, SERIES, plt, style, title
from mmlab.scenarios import build_scenario, load_simulation_config
from run_backtest import AS, HORIZONS, NAIVE, load_day, run_job

HALF_SPREAD = 1.3           # the value picked on the train days in reports/backtest.md
WIDE_HALF_SPREADS = (2.0, 3.0, 4.0)     # section 4: added later as a check of the simulator
INFORMED_HORIZONS = (1, 2, 5)
SIM_DAYS = 14               # simulated days per market and strategy
DAY = 86_400
REPLAY_SEEDS = 4            # fill lotteries per recorded price path
FIRST_SEED = 4000           # not used by any earlier experiment

STRATEGY_LABELS = {NAIVE: "Naive (fixed spread)", AS: "Avellaneda-Stoikov"}
FIGURE_LABELS = {      # names in the tables -> plain labels in the figure
    "simulation: original A": "Simulation: random flow, assumed parameters",
    "simulation: original B": "Simulation: informed traders, assumed parameters",
    "simulation: calibrated A": "Simulation: random flow, fitted to data",
    "simulation: calibrated B": "Simulation: informed traders, fitted to data",
    "calibrated B on real prices: train": "Fitted simulation on real prices (fitting days)",
    "REAL: train": "Backtest on real data (fitting days)",
    "calibrated B on real prices: validation": "Fitted simulation on real prices (validation day)",
    "REAL: validation": "Backtest on real data (validation day)",
}


def load_backtest_config() -> dict:
    with open("configs/backtest.toml", "rb") as f:
        return tomllib.load(f)


def probe_job(job: tuple) -> dict[int, pd.DataFrame]:
    symbol, date, half_spread, lot_size, latency_ms, queue_model = job
    start, _ = day_bounds_us(dt.date.fromisoformat(date))
    return probe_orders(*load_day(symbol, date), start, half_spread, lot_size, latency_ms, queue_model, INFORMED_HORIZONS)


class RecordedPrice:
    """Mixed into a market: the price path is a recorded day instead of a random walk."""

    recorded: np.ndarray

    def reset(self, seed: int, n_steps: int) -> None:
        super().reset(seed, n_steps)
        self.price_path = self.recorded


class RecordedInformedMarket(RecordedPrice, InformedFlowMarket):
    name = "informed flow, recorded price"


def simulate_day(job: tuple, half_spread: float = HALF_SPREAD) -> dict:
    """One simulated day, summarised exactly like a recorded day in run_backtest.run_job.

    job = (market parameters, strategy name, seed[, (symbol, date) of a recorded price path])
    """
    market_params, strategy_name, seed, *recorded = job
    market = (InformedFlowMarket if "informed_share" in market_params else RandomFlowMarket)(**market_params)
    n_steps = DAY
    if recorded:
        market = RecordedInformedMarket(**market_params)
        market.recorded = price_on_grid(load_day(*recorded[0])[0])
        n_steps = market.recorded.size - 1 - market.extra_steps
    cfg = load_simulation_config("configs/simulation.toml")
    cfg["strategy"]["half_spread"] = half_spread
    strategy = {s.name: s for s in build_scenario(cfg, "A").strategies}[strategy_name]   # same strategy as in the backtest
    r = run_simulation(market, strategy, MicropriceModel(), n_steps, seed)
    edges = np.minimum(np.arange(0, DAY + 1, 3600), n_steps)
    return {"fills": len(r.fills), "pnl": r.pnl, "hourly_pnl": np.diff(r.equity[edges]),
            "mean_abs_q": np.abs(r.inventory).mean(), "markout": mean_markouts(r, 10)[[0, 1, 10]]}


def real_day(job: dict) -> dict:
    r = run_job(job)
    return r | {"markout": r["markout"][[0] + [1 + HORIZONS.index(h) for h in (1, 10)]]}


def summary(rows: list[dict]) -> dict:
    fills = sum(r["fills"] for r in rows)
    hourly = np.concatenate([r["hourly_pnl"] for r in rows])
    return {"fills_h": fills / hourly.size, "pnl_fill": sum(r["pnl"] for r in rows) / fills,
            "pnl_h": hourly.mean(), "se": standard_error(hourly), "sd": hourly.std(ddof=1),
            "markout": np.average([r["markout"] for r in rows], axis=0, weights=[r["fills"] for r in rows]),
            "abs_q": np.mean([r["mean_abs_q"] for r in rows])}


def format_row(s: dict) -> dict:
    return {"fills / h": f"{s['fills_h']:.0f}", "PnL per fill (ticks)": f"{s['pnl_fill']:+.2f}",
            "PnL / h ± SE": f"{s['pnl_h']:.0f} ± {s['se']:.0f}", "sd of hourly PnL": f"{s['sd']:.0f}",
            "markout 0 / 1 s / 10 s": " / ".join(f"{v:+.2f}" for v in s["markout"]),
            "mean abs. inventory": f"{s['abs_q']:.1f}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    out = Path(args.out)
    bt = load_backtest_config()
    split = load_data_config("configs/data.toml").split
    train, validation = ([str(d) for d in split[k]] for k in ("train", "validation"))
    assert not set(train + validation) & {str(d) for d in split["test"]}, "test day must not be used"
    base = load_simulation_config("configs/simulation.toml")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # ---- 1. Calibration
        jobs = [(bt["symbol"], d, h, bt["lot_size"], bt["latency_ms"], bt["queue_model"])
                for d in train + validation for h in PROBE_HALF_SPREADS]
        probes = dict(zip(((j[1], j[2]) for j in jobs), pool.map(probe_job, jobs)))

        def pooled(days, horizon=1):
            return pd.concat([probes[d, h][horizon] for d in days for h in PROBE_HALF_SPREADS])

        fits = {z: fit_fill_rate(pooled(train, z), with_informed=True) for z in INFORMED_HORIZONS}
        horizon = max(fits, key=lambda z: fits[z].log_likelihood)
        fit_a, fit_b = fit_fill_rate(pooled(train, horizon), with_informed=False), fits[horizon]
        sigma_day = {d: volatility(load_day(bt["symbol"], d)[0]) for d in train + validation}
        sigma = float(np.sqrt(np.mean([sigma_day[d] ** 2 for d in train])))     # average the variances
        markets = {
            "original A": dict(sigma=base["market"]["sigma"], arrival_rate=base["market"]["arrival_rate"],
                               decay=base["market"]["decay"]),
            "original B": dict(sigma=base["market"]["sigma"], arrival_rate=base["market"]["arrival_rate"],
                               decay=base["market"]["decay"], informed_share=base["scenarios"]["B"]["informed_share"],
                               informed_horizon=base["scenarios"]["B"]["informed_horizon"]),
            "calibrated A": dict(sigma=sigma, arrival_rate=fit_a.arrival_rate, decay=fit_a.decay),
            "calibrated B": dict(sigma=sigma, arrival_rate=fit_b.arrival_rate, decay=fit_b.decay,
                                 informed_share=fit_b.informed_share, informed_horizon=float(horizon)),
        }

        # ---- 2. Same strategies in all markets and on the recorded days
        sim_jobs = [(m, s, FIRST_SEED + i) for m in markets.values() for s in (NAIVE, AS) for i in range(SIM_DAYS)]
        sims = list(pool.map(simulate_day, sim_jobs))
        replay_jobs = [(markets["calibrated B"], s, FIRST_SEED + i, (bt["symbol"], d))
                       for d in train + validation for s in (NAIVE, AS) for i in range(REPLAY_SEEDS)]
        replays = list(pool.map(simulate_day, replay_jobs))
        real_jobs = [dict(symbol=bt["symbol"], lot_size=bt["lot_size"], latency_ms=bt["latency_ms"],
                          interval_s=bt["interval_s"], queue_model=bt["queue_model"], fair_value="microprice",
                          strategy=s, half_spread=HALF_SPREAD, date=d) for s in (NAIVE, AS) for d in train + validation]
        real = list(pool.map(real_day, real_jobs))
        wide_rows = []
        for h in WIDE_HALF_SPREADS:
            jobs_h = [(markets["calibrated B"], AS, FIRST_SEED + i) for i in range(SIM_DAYS // 2)]
            simulated = summary(list(pool.map(partial(simulate_day, half_spread=h), jobs_h)))
            days_h = [j | {"half_spread": h} for j in real_jobs if j["strategy"] == AS]
            recorded = summary(list(pool.map(real_day, days_h)))
            wide_rows.append({"half spread": h} | {f"{name}, {c}": format_row(s)[c] for name, s in (
                ("calibrated B", simulated), ("REAL", recorded)) for c in ("PnL per fill (ticks)", "PnL / h ± SE")})

        # Would better inputs have saved the strategy? Everything fitted on the train days only.
        inputs = {
            "main variant: microprice, assumed sigma and k": {},
            "regression fair value, 1 s horizon": {"fair_value": "regression 1"},
            "regression fair value, 5 s horizon": {"fair_value": "regression 5"},
            "fitted sigma and k, formula spread": {"half_spread": None, "strategy_market": {
                "sigma": sigma, "decay": fit_b.decay}},
        }
        input_rows = []
        for name, change in inputs.items():
            runs = list(pool.map(real_day, [j | change for j in real_jobs if j["strategy"] == AS]))
            input_rows += [{"inputs": name, "days": label} | format_row(summary([r for r in runs if r["date"] in days]))
                           for label, days in (("train", train), ("validation", validation))]

    result = {}
    for name, m in markets.items():
        for s in (NAIVE, AS):
            result["simulation: " + name, s] = summary([r for j, r in zip(sim_jobs, sims) if j[0] is m and j[1] == s])
    for label, days in (("REAL: train", train), ("REAL: validation", validation)):
        for s in (NAIVE, AS):
            result[label.replace("REAL", "calibrated B on real prices"), s] = summary(
                [r for j, r in zip(replay_jobs, replays) if j[1] == s and j[3][1] in days])
        for s in (NAIVE, AS):
            result[label, s] = summary([r for r in real if r["strategy"] == s and r["date"] in days])
    rows = pd.DataFrame([{"strategy": s, "market": name} | format_row(result[name, s])
                         for s in (NAIVE, AS) for name in dict.fromkeys(k[0] for k in result)])

    out.mkdir(exist_ok=True)
    (out / "calibration.json").write_text(json.dumps({
        "symbol": bt["symbol"], "train_days": train, "half_spread": HALF_SPREAD, "markets": markets,
        "prediction": {s: {k: (v.tolist() if isinstance(v, np.ndarray) else float(v))
                           for k, v in result["simulation: calibrated B", s].items()} for s in (NAIVE, AS)},
    }, indent=2) + "\n", encoding="utf-8")

    # ---- Figures
    (out / "figures").mkdir(exist_ok=True)
    orders = pooled(train, horizon)
    orders["bin"] = (orders["d"] * 2).round() / 2
    observed = orders.groupby(["informed", "bin"])["filled"].agg(["mean", "count"]).query("count >= 500")
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.linspace(0, 4, 200)
    for color, flag, label in ((SERIES[1], True, "price passes our quote within 1 s"),
                               (SERIES[0], False, "it does not")):
        points = observed.loc[flag]
        ax.plot(points.index, points["mean"], "o", color=color, markersize=6, label=label)
        ax.plot(x, fill_probability(x, flag, fit_b.arrival_rate, fit_b.decay, fit_b.informed_share), color=color, linewidth=1.3)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("distance between fair value and our quote (ticks)", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("share of orders filled within 1 s", color=INK_SECONDARY, fontsize=9)
    ax.legend(fontsize=8, frameon=False, labelcolor=INK, loc="center right")
    style(ax)
    title(fig, f"{bt['symbol']}, train days: when are we filled? (dots = data, lines = fitted market B)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "fill_probability.png", dpi=150)
    plt.close(fig)

    names = list(dict.fromkeys(k[0] for k in result))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, key, label in ((axes[0], "pnl_fill", "PnL per fill (ticks)"), (axes[1], "fills_h", "fills per hour")):
        for color, s, shift in ((SERIES[0], NAIVE, 0.2), (SERIES[1], AS, -0.2)):
            values = [result[n, s][key] for n in names]
            bars = ax.barh(y + shift, values, height=0.36, color=color, label=STRATEGY_LABELS[s])
            ax.bar_label(bars, fmt="%+.2f" if key == "pnl_fill" else "%.0f", padding=3, fontsize=8, color=INK)
        ax.axvline(0, color=REFERENCE, linewidth=1)
        ax.margins(x=0.18)
        style(ax)
        ax.grid(False)
        ax.set_xlabel(label, color=INK_SECONDARY, fontsize=9)
    axes[0].set_yticks(y, [FIGURE_LABELS[n] for n in names])
    for tick, name in zip(axes[0].get_yticklabels(), names):
        if name.startswith("REAL"):
            tick.set(fontweight="bold", color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=2, fontsize=8, frameon=False, labelcolor=INK)
    title(fig, "Same strategies, simulation vs. reality (before fees)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "sim_vs_reality.png", dpi=150)
    plt.close(fig)

    # ---- Report
    fit_rows = []
    for label, days, z in [(d, [d], horizon) for d in train] + [("**train (used)**", train, horizon)] \
            + [(f"{d} (check only)", [d], horizon) for d in validation]:
        a, b = (fit_fill_rate(pooled(days, z), flag) for flag in (False, True))
        fit_rows.append({"days": label, "sigma": f"{np.sqrt(np.mean([sigma_day[d] ** 2 for d in days])):.2f}",
                         "A (market A)": f"{a.arrival_rate:.2f}", "k (market A)": f"{a.decay:.2f}",
                         "A (market B)": f"{b.arrival_rate:.2f}", "k (market B)": f"{b.decay:.2f}",
                         "alpha (market B)": f"{b.informed_share:.3f}"})
    horizon_rows = [{"horizon (s)": z, "alpha": f"{f.informed_share:.2f}", "log-likelihood per order": f"{f.log_likelihood:.4f}"}
                    for z, f in fits.items()] + [{"horizon (s)": "none (market A)", "alpha": "0",
                                                  "log-likelihood per order": f"{fit_a.log_likelihood:.4f}"}]
    shares = observed["mean"].unstack(0).rename(columns={True: "price passes our quote", False: "it does not"})
    filled = orders[orders["filled"]]
    walk = np.random.default_rng(0).normal(0, 1, 1_000_000)
    moves = {d: np.diff(price_on_grid(load_day(bt["symbol"], d)[0])) for d in train + validation}
    move_rows = [{"one-second price moves": label, "sd (ticks)": f"{x.std():.2f}",
                  "below a quarter tick": f"{(np.abs(x) < 0.25).mean():.0%}",
                  "beyond 4 sd": f"{(np.abs(x) > 4 * x.std()).mean():.3%}"}
                 for label, x in [("random walk (calibrated)", walk * sigma)] + list(moves.items())]
    text = f"""# Simulation versus reality

Generated by `scripts/compare_reality.py`. {bt['symbol']}, half spread {HALF_SPREAD:g} for both strategies, before fees.
Parameters are fitted on the train days ({", ".join(train)}); the validation day ({", ".join(validation)}) is only compared.

## 1. When are we filled?

Probe orders at many distances were sent through the backtest (queue model: {bt['queue_model']}).
Share filled within one second, by distance to the fair value:

{shares.rename_axis("distance (ticks)").map(lambda v: f"{v:.1%}").to_markdown()}

![fill probability](figures/fill_probability.png)

**{filled['informed'].mean():.0%} of all probe fills happened in a second in which the fair value moved through our price.**

## 2. Calibration (maximum likelihood with the simulator's own fill formula)

{pd.DataFrame(fit_rows).to_markdown(index=False)}

Sigma in ticks per sqrt(second), A per second, k per tick. Assumed until now: sigma 1, A 0.5, k 1, alpha 0.3.

How far ahead do the "informed" traders look? Higher log-likelihood = better fit:

{pd.DataFrame(horizon_rows).to_markdown(index=False)}

Alpha is an *effective* number. It does not mean that {fit_b.informed_share:.0%} of the traders know the future: an order in
the way of a moving price is filled mechanically, whoever trades. For the market maker the effect is the same.

## 3. Same strategies in all markets

{SIM_DAYS} simulated days per market; hours are cut the same way in simulation and reality.

![comparison](figures/sim_vs_reality.png)

{rows.to_markdown(index=False)}

*calibrated B on real prices*: the simulator's fill rule with the recorded microprice path instead of a random
walk ({REPLAY_SEEDS} fill lotteries per day). What changes against *calibrated B* is due to the price process only;
what is still missing against *REAL* is due to the fill rule.

Why the price process matters: the real price mostly stands still and then jumps.

{pd.DataFrame(move_rows).to_markdown(index=False)}

## 4. Where the calibrated simulator misleads: wide quotes

Avellaneda-Stoikov with wider quotes, simulation against the backtest on the train and validation days.

{pd.DataFrame(wide_rows).to_markdown(index=False)}

The simulator says that quoting wide enough makes money. The backtest says it does not: a wide quote is
filled by exactly those large jumps that the random walk does not have. Do not choose a spread with this simulator.

## 5. Would better inputs have saved the strategy?

Avellaneda-Stoikov on the recorded days, with the fair value regression or with sigma and k fitted to the data
(all fitted on the train days).

{pd.DataFrame(input_rows).to_markdown(index=False)}
"""
    (out / "sim_vs_reality.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
