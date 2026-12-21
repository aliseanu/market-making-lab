"""Describe the processed data: a Markdown report plus two figures.

Writes:
    reports/data_report.md
    reports/figures/spread_share.png   time-weighted spread distribution (in ticks)
    reports/figures/activity.png       quote updates and trades per minute over the UTC day

Usage:
    python scripts/data_report.py [--config configs/data.toml] [--data data/processed] [--out reports]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mmlab.config import load_data_config
from mmlab.data.cleaning import day_bounds_us
from mmlab.data.stats import counts_per_minute, time_weighted_spread_share

BLUE = "#257de0"        # one series per panel -> one color
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
BIN_MINUTES = 10        # smooth the activity lines into 10-minute averages


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_day(data_dir: Path, symbol: str, day):
    folder = data_dir / symbol
    quotes = pd.read_parquet(folder / f"{day}_quotes.parquet", columns=["timestamp", "spread_ticks", "mid"])
    trades = pd.read_parquet(folder / f"{day}_trades.parquet", columns=["timestamp"])
    meta = json.loads((folder / f"{day}_meta.json").read_text())
    return quotes, trades, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.toml")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    rows, removed_rows = [], []
    spread = {}      # symbol -> DataFrame (days x buckets)
    activity = {}    # symbol -> {"quotes": array (days x bins), "trades": ...}

    for symbol in cfg.symbols:
        shares, q_act, t_act = [], [], []
        for day in cfg.dates:
            quotes, trades, meta = load_day(Path(args.data), symbol, day)
            start, end = day_bounds_us(day)
            share = time_weighted_spread_share(quotes, end)
            shares.append(share)
            q_act.append(counts_per_minute(quotes["timestamp"], start).reshape(-1, BIN_MINUTES).mean(axis=1))
            t_act.append(counts_per_minute(trades["timestamp"], start).reshape(-1, BIN_MINUTES).mean(axis=1))

            q, t = meta["quotes"], meta["trades"]
            rows.append({
                "symbol": symbol,
                "date": str(day),
                "tick": meta["tick_size"],
                "median mid": f"{quotes['mid'].median():,.3f}",
                "tick in bps": f"{meta['tick_size'] / quotes['mid'].median() * 1e4:.2f}",
                "quote updates": f"{q['rows_out']:,}",
                "trades": f"{t['rows_out']:,}",
                "spread = 1 tick (time)": f"{share['1']:.1%}",
                "quote gaps >= 5 s": meta["quote_gaps"]["count"],
                "longest gap (s)": f"{meta['quote_gaps']['longest_seconds']:.1f}",
                "median latency (ms)": f"{meta['latency_ms']['quotes']['median']:.1f}",
            })
            for kind in ("quotes", "trades"):
                log = meta[kind]
                removed_rows.append({"symbol": symbol, "date": str(day), "type": kind,
                                     "rows in": log["rows_in"], **log["removed"],
                                     "out of order (info)": log["info"]["out_of_order"]})
        spread[symbol] = pd.DataFrame(shares, index=[str(d) for d in cfg.dates])
        activity[symbol] = {"quotes": np.array(q_act), "trades": np.array(t_act)}

    # ---- Figure 1: time-weighted spread distribution, one panel per symbol
    fig, axes = plt.subplots(1, len(cfg.symbols), figsize=(4.2 * len(cfg.symbols), 3.4), sharey=True)
    for ax, symbol in zip(np.atleast_1d(axes), cfg.symbols):
        mean_share = spread[symbol].mean(axis=0)  # every day weighted equally
        bars = ax.bar(mean_share.index, mean_share.values * 100, color=BLUE, width=0.6)
        ax.bar_label(bars, labels=[f"{v:.1%}" if v >= 0.005 else "" for v in mean_share.values],
                     padding=3, fontsize=8, color=INK)
        ax.set_title(symbol, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("spread (ticks)", color=INK_SECONDARY, fontsize=9)
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("share of time (%)", color=INK_SECONDARY, fontsize=9)
    fig.suptitle(f"Time-weighted spread distribution, mean of {len(cfg.dates)} days",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "figures" / "spread_share.png", dpi=150)
    plt.close(fig)

    # ---- Figure 2: activity over the day (line = mean over days, band = min..max)
    hours = (np.arange(1440 // BIN_MINUTES) * BIN_MINUTES + BIN_MINUTES / 2) / 60
    fig, axes = plt.subplots(len(cfg.symbols), 2, figsize=(10, 2.8 * len(cfg.symbols)), sharex=True)
    axes = np.atleast_2d(axes)
    for r, symbol in enumerate(cfg.symbols):
        for c, (kind, label) in enumerate([("quotes", "quote updates / min"), ("trades", "trades / min")]):
            ax = axes[r, c]
            data = activity[symbol][kind]
            ax.fill_between(hours, data.min(axis=0), data.max(axis=0), color=BLUE, alpha=0.15, linewidth=0)
            ax.plot(hours, data.mean(axis=0), color=BLUE, linewidth=1.5)
            ax.set_title(f"{symbol}: {label}", fontsize=10, color=INK, loc="left")
            ax.set_xlim(0, 24)
            ax.set_xticks(range(0, 25, 4))
            ax.set_ylim(bottom=0)
            style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("hour of day (UTC)", color=INK_SECONDARY, fontsize=9)
    fig.suptitle(f"Activity per minute ({BIN_MINUTES}-min averages): line = mean of "
                 f"{len(cfg.dates)} days, band = min to max", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "figures" / "activity.png", dpi=150)
    plt.close(fig)

    # ---- Markdown report
    overview = pd.DataFrame(rows)
    removed = pd.DataFrame(removed_rows).fillna(0)
    spread_tables = "\n\n".join(
        f"**{s}** (share of time per day)\n\n" + spread[s].map(lambda v: f"{v:.1%}").to_markdown()
        for s in cfg.symbols)

    text = f"""# Data report

Generated by `scripts/data_report.py` from `data/processed/`. Source: Tardis.dev,
exchange `{cfg.exchange}`, first day of each month (free tier). All times UTC.

## Overview

{overview.to_markdown(index=False)}

- *tick in bps*: one tick relative to the price, in basis points (1 bp = 0.01 %).
- *spread = 1 tick (time)*: share of the day during which the best bid and ask were
  exactly one tick apart (time-weighted, see `mmlab.data.stats`).
- *median latency*: exchange timestamp to arrival at the Tardis recorder.

## Spread distribution

![spread share](figures/spread_share.png)

{spread_tables}

## Activity over the day

![activity](figures/activity.png)

## Cleaning log

Rows removed per rule (each row is counted under the first rule that removes it).
"Out of order" counts rows whose exchange timestamp is smaller than the previous
row's; they are sorted, not removed.

{removed.to_markdown(index=False)}
"""
    (out / "data_report.md").write_text(text, encoding="utf-8")
    print(f"wrote {out / 'data_report.md'} and 2 figures")


if __name__ == "__main__":
    main()
