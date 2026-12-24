"""Backtest both strategies on recorded data with a queue-position fill model.

Uses the train and validation days only. The best half spread is picked on the TRAIN days
and checked on the VALIDATION day. The test day is refused here.

Uncertainty: each day is cut into 24 hourly PnLs; SE = sd / sqrt(number of hours). Hours of
the same day share the same market conditions, so with three days this SE is too optimistic.

Writes: reports/backtest.md, reports/figures/backtest_markouts.png, reports/figures/backtest_equity.png

Usage:
    python scripts/run_backtest.py [--workers 6]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mmlab.analysis.hypothesis import paired_test
from mmlab.analysis.metrics import max_drawdown, standard_error
from mmlab.analysis.montecarlo import FAIR_VALUES
from mmlab.backtest.engine import all_trades_markout, markouts, run_backtest
from mmlab.config import load_data_config
from mmlab.data.cleaning import day_bounds_us
from mmlab.fairvalue.models import LinearImbalanceModel
from mmlab.plots import INK, INK_SECONDARY, REFERENCE, SERIES, plt, style, title
from mmlab.scenarios import build_scenario, load_simulation_config

NAIVE, AS = "naive", "avellaneda-stoikov"
HORIZONS = [0.1, 0.5, 1, 2, 5, 10, 30]


def load_day(symbol: str, date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = Path("data/processed") / symbol
    quotes = pd.read_parquet(folder / f"{date}_quotes.parquet",
                             columns=["timestamp", "bid_ticks", "ask_ticks", "bid_amount", "ask_amount"])
    trades = pd.read_parquet(folder / f"{date}_trades.parquet",
                             columns=["timestamp", "price_ticks", "sign", "amount"])
    return quotes, trades


def benchmark(symbol: str, date: str) -> dict:
    values = all_trades_markout(*load_day(symbol, date), [0, 1, 10])
    return {"day": date} | {f"after {h} s": f"{v:+.2f}" for h, v in zip((0, 1, 10), values)}


def fair_value_model(name: str, symbol: str):
    """"mid", "microprice" or "regression <horizon>": the regression fitted on the train days."""
    if name in FAIR_VALUES:
        return FAIR_VALUES[name]()
    params = json.loads(Path("reports/fair_value_params.json").read_text(encoding="utf-8"))[symbol][name.split()[1]]
    return LinearImbalanceModel.from_parameters(params["alpha"], params["beta"])


def run_job(job: dict) -> dict:
    """One day, one strategy, one set of assumptions.

    Optional: job["strategy_market"] = {"sigma": ..., "decay": ...}, what the strategy believes about the market.
    half_spread = None uses the Avellaneda-Stoikov formula.
    """
    quotes, trades = load_day(job["symbol"], job["date"])
    start, _ = day_bounds_us(dt.date.fromisoformat(job["date"]))
    cfg = load_simulation_config("configs/simulation.toml")
    cfg["market"].update(job.get("strategy_market", {}))
    if job["half_spread"] is not None:
        cfg["strategy"]["half_spread"] = job["half_spread"]
    strategy = {s.name: s for s in build_scenario(cfg, "A").strategies}[job["strategy"]]

    r = run_backtest(quotes, trades, start, strategy, fair_value_model(job["fair_value"], job["symbol"]), job["lot_size"],
                     job["latency_ms"], job["interval_s"], job["queue_model"])
    m = markouts(r, quotes, start, HORIZONS)
    edges = np.searchsorted(r.t, np.arange(0, 86_401, 3_600))
    edges[-1] = r.t.size - 1
    price = float(np.median(r.mid))
    return job | {
        "fills": len(r.fills), "pnl": r.equity[-1], "spread_pnl": r.spread_pnl, "inventory_pnl": r.inventory_pnl,
        "hourly_pnl": np.diff(r.equity[edges]), "max_drawdown": max_drawdown(r.equity),
        "mean_abs_q": np.abs(r.inventory).mean(), "rejected": r.rejected, "decisions": r.t.size - 1,
        "markout": m[[0, *HORIZONS]].mean().to_numpy(), "tick_bps": 1e4 / price,
        "t": r.t[::60], "equity": r.equity[::60],
    }


def summarise(rows: list[dict]) -> dict:
    """Pool several days of the same variant."""
    fills = sum(r["fills"] for r in rows)
    pnl = sum(r["pnl"] for r in rows)
    hourly = np.concatenate([r["hourly_pnl"] for r in rows])
    markout = np.average([r["markout"] for r in rows], axis=0, weights=[r["fills"] for r in rows])
    tick_bps = np.average([r["tick_bps"] for r in rows], weights=[r["fills"] for r in rows])
    return {
        "fills / h": f"{fills / hourly.size:.0f}",
        "gross PnL / h ± SE": f"{hourly.mean():.1f} ± {standard_error(hourly):.1f}",
        "PnL per fill (ticks)": f"{pnl / fills:+.3f}",
        "break-even fee (bps)": f"{pnl / fills * tick_bps:+.2f}",
        "markout 0 / 1 s / 10 s": " / ".join(f"{markout[[0, *HORIZONS].index(h)]:+.2f}" for h in (0, 1, 10)),
        "mean abs. inventory": f"{np.mean([r['mean_abs_q'] for r in rows]):.1f}",
        "rejected orders": f"{sum(r['rejected'] for r in rows) / sum(r['decisions'] for r in rows):.1%}",
        "max drawdown": f"{max(r['max_drawdown'] for r in rows):.0f}",
        "_hourly": hourly, "_markout": markout, "_per_fill": pnl / fills, "_fills_h": fills / hourly.size, "_tick_bps": tick_bps,
    }


def table(rows: list[dict]) -> str:
    return pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]).to_markdown(index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    with open("configs/backtest.toml", "rb") as f:
        bt = tomllib.load(f)
    split = load_data_config("configs/data.toml").split
    train, validation = ([str(d) for d in split[k]] for k in ("train", "validation"))
    days = train + validation
    assert not set(days) & {str(d) for d in split["test"]}, "test day must not be used"

    base = dict(symbol=bt["symbol"], lot_size=bt["lot_size"], latency_ms=bt["latency_ms"], interval_s=bt["interval_s"],
                queue_model=bt["queue_model"], fair_value="microprice")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [base | dict(strategy=s, half_spread=h, date=d)
                for s in (NAIVE, AS) for h in bt["half_spreads"] for d in days]
        results = list(pool.map(run_job, jobs))

        def pick(date_list, **conditions):
            return [r for r in results if r["date"] in date_list and all(r[k] == v for k, v in conditions.items())]

        # Choose the half spread on the train days only, by PnL per hour of Avellaneda-Stoikov.
        best = max(bt["half_spreads"], key=lambda h: sum(r["pnl"] for r in pick(train, strategy=AS, half_spread=h)))

        variants = {
            "main variant (50 ms, pessimistic, 1 s, microprice)": {},
            "latency 0 ms": dict(latency_ms=0.0), "latency 200 ms": dict(latency_ms=200.0),
            "proportional cancellations": dict(queue_model="proportional"),
            "always first in the queue (optimistic)": dict(queue_model="front"),
            "decision every 0.1 s": dict(interval_s=0.1),
            "fair value = mid": dict(fair_value="mid"),
        }
        chosen = base | dict(strategy=AS, half_spread=best)
        extra = {name: list(pool.map(run_job, [chosen | change | dict(date=d) for d in days])) if change
                 else pick(days, strategy=AS, half_spread=best) for name, change in variants.items()}
        all_trades = list(pool.map(benchmark, [bt["symbol"]] * len(days), days))

    spreads = [{"strategy": s, "half spread": h, "days": label} | summarise(pick(dates, strategy=s, half_spread=h))
               for s in (NAIVE, AS) for h in bt["half_spreads"] for label, dates in (("train", train), ("validation", validation))]
    sensitivity = [{"variant": name} | summarise(rows) for name, rows in extra.items()]
    main_row = sensitivity[0]
    fee_rows = [{"maker fee (bps)": f"{fee:+.1f}", "fee per fill (ticks)": f"{fee / main_row['_tick_bps']:+.2f}",
                 "net PnL per fill (ticks)": f"{main_row['_per_fill'] - fee / main_row['_tick_bps']:+.2f}",
                 "net PnL / h": f"{(main_row['_per_fill'] - fee / main_row['_tick_bps']) * main_row['_fills_h']:.0f}"}
                for fee in bt["fees_bps"]]

    # Same hours, both strategies: pair them.
    hours = {s: np.concatenate([r["hourly_pnl"] for r in pick(days, strategy=s, half_spread=best)]) for s in (NAIVE, AS)}
    versus = paired_test(hours[NAIVE], hours[AS])

    # ---- Figures
    (Path(args.out) / "figures").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(bt["half_spreads"]), figsize=(3.1 * len(bt["half_spreads"]), 3.4), sharey=True)
    x = np.arange(len(HORIZONS) + 1)
    for ax, h in zip(axes, bt["half_spreads"]):
        for color, s in zip(SERIES, (NAIVE, AS)):
            ax.plot(x, summarise(pick(days, strategy=s, half_spread=h))["_markout"], "o-", color=color,
                    linewidth=1.5, markersize=4, label=s)
        ax.axhline(0, color=REFERENCE, linewidth=1)
        ax.set_xticks(x, ["0", *(f"{v:g}" for v in HORIZONS)])
        ax.set_title(f"half spread {h:g}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("seconds after the fill", color=INK_SECONDARY, fontsize=9)
        style(ax)
    axes[0].set_ylabel("markout per fill (ticks)", color=INK_SECONDARY, fontsize=9)
    axes[-1].legend(fontsize=8, frameon=False, labelcolor=INK)
    title(fig, f"{bt['symbol']}, real data: what a fill is worth later (3 days, before fees)")
    fig.tight_layout()
    fig.savefig(Path(args.out) / "figures" / "backtest_markouts.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(days), figsize=(3.6 * len(days), 3.2), sharey=True)
    for ax, day in zip(axes, days):
        for color, s in zip(SERIES, (NAIVE, AS)):
            (r,) = pick([day], strategy=s, half_spread=best)
            ax.plot(r["t"] / 3600, r["equity"], color=color, linewidth=1.2, label=s)
        ax.axhline(0, color=REFERENCE, linewidth=1)
        ax.set_title(f"{day} ({'train' if day in train else 'validation'})", fontsize=10, color=INK, loc="left")
        ax.set_xticks(range(0, 25, 6))
        ax.set_xlabel("hour (UTC)", color=INK_SECONDARY, fontsize=9)
        style(ax)
    axes[0].set_ylabel("equity before fees (ticks x lots)", color=INK_SECONDARY, fontsize=9)
    axes[0].legend(fontsize=8, frameon=False, labelcolor=INK)
    title(fig, f"{bt['symbol']}, half spread {best:g}: equity over the day")
    fig.tight_layout()
    fig.savefig(Path(args.out) / "figures" / "backtest_equity.png", dpi=150)
    plt.close(fig)

    text = f"""# Backtest on real data ({bt['symbol']})

Generated by `scripts/run_backtest.py`. Train: {", ".join(train)}; validation: {", ".join(validation)}. The test
day is not used here. One lot = {bt['lot_size']:g} LINK. PnL in ticks x lots, **before fees**. One tick is about
{main_row['_tick_bps']:.2f} bps of the price.

## 1. Half spread and strategy (main variant: {bt['latency_ms']:g} ms latency, pessimistic queue, one decision per second)

{table(spreads)}

- *break-even fee*: the maker fee at which the PnL is exactly zero. Negative = needs a rebate.
- *markout*: ticks per fill against the mid just before the fill, 1 s and 10 s later.
- *rejected orders*: post-only orders that arrived too late, per decision. Must stay small, otherwise
  the strategy is not really quoting.
- The SE treats hours as independent; with only three days it is too optimistic.

![markouts](figures/backtest_markouts.png)

**Naive versus Avellaneda-Stoikov**, half spread {best:g}, {hours[AS].size} paired hours: PnL difference
{versus.mean_diff:+.0f} ± {versus.se:.0f} per hour (p = {versus.p_value:.2g}); sd of the hourly PnL {hours[NAIVE].std(ddof=1):.0f} (naive) vs {hours[AS].std(ddof=1):.0f}.

**Check without any fill model:** average markout (ticks) of the passive side of *all* recorded trades.

{pd.DataFrame(all_trades).to_markdown(index=False)}

Negative numbers mean: the average resting order in this market loses before fees. This does not
depend on our fill model. It does not rule out that a more selective strategy could earn money.

## 2. How much do the assumptions matter?

Avellaneda-Stoikov with half spread {best:g} (best on the train days), all three days. The best value is the
widest one tried: when every fill loses, fewer fills look better. This is not evidence for an optimum.

{table(sensitivity)}

![equity](figures/backtest_equity.png)

## 3. Fees (same variant, main assumptions)

{pd.DataFrame(fee_rows).to_markdown(index=False)}
"""
    (Path(args.out) / "backtest.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
