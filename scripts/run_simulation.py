"""Run both strategies once on market A (same seed, same price path) and plot the result.

This is an illustration of ONE random path, not evidence that one strategy is
better. The statistical comparison over many seeds follows in a later step.

Usage:
    python scripts/run_simulation.py [--seed 1] [--config configs/simulation.toml] [--out reports]
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

import numpy as np

from mmlab.engine.simulator import run_simulation
from mmlab.fairvalue.models import MicropriceModel
from mmlab.markets.random_flow import RandomFlowMarket
from mmlab.plots import INK, INK_SECONDARY, REFERENCE, SERIES, plt, style, title
from mmlab.strategies.avellaneda_stoikov import AvellanedaStoikovStrategy
from mmlab.strategies.naive import NaiveStrategy


def build_strategies(cfg: dict):
    m, s = cfg["market_a"], cfg["strategy"]
    limits = dict(size=s["size"], max_inventory=s["max_inventory"])
    avellaneda = AvellanedaStoikovStrategy(gamma=s["gamma"], sigma=m["sigma"], k=m["decay"], tau=s["tau"], **limits)
    return NaiveStrategy(half_spread=avellaneda.half_spread, **limits), avellaneda


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--config", default="configs/simulation.toml")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    strategies = build_strategies(cfg)
    results = {s.name: run_simulation(RandomFlowMarket(**cfg["market_a"]), s, MicropriceModel(),
                                      cfg["run"]["n_steps"], args.seed, cfg["run"]["fee_per_unit"])
               for s in strategies}

    print(f"market A, seed {args.seed}, half spread at zero inventory {strategies[1].half_spread:.2f} ticks")
    print(f"{'strategy':<20}{'fills':>7}{'PnL':>9}{'spread':>9}{'inventory':>11}{'mean |q|':>10}{'max |q|':>9}")
    for name, r in results.items():
        q = np.abs(r.inventory)
        print(f"{name:<20}{len(r.fills):>7}{r.pnl:>9.1f}{r.spread_pnl:>9.1f}{r.inventory_pnl:>11.1f}"
              f"{q.mean():>10.1f}{q.max():>9.0f}")

    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    mid = next(iter(results.values())).mid
    axes[0].plot(np.arange(mid.size) / 60, mid - mid[0], color=INK_SECONDARY, linewidth=1)
    axes[0].set_title("Mid price, change since start (ticks), same path for both", fontsize=10, color=INK, loc="left")
    for color, (name, r) in zip(SERIES, results.items()):
        axes[1].plot(r.t / 60, r.inventory, color=color, linewidth=1.2, label=name)
        axes[2].plot(r.t / 60, r.equity, color=color, linewidth=1.5, label=name)
    axes[1].set_title("Inventory (units)", fontsize=10, color=INK, loc="left")
    axes[2].set_title("Equity, marked to mid (ticks x units)", fontsize=10, color=INK, loc="left")
    for ax in axes:
        style(ax)
        ax.axhline(0, color=REFERENCE, linewidth=0.8)
        ax.set_xlim(0, mid.size / 60)
    axes[2].legend(fontsize=9, frameon=False, labelcolor=INK, loc="upper left")
    axes[2].set_xlabel("minutes", color=INK_SECONDARY, fontsize=9)
    title(fig, f"One simulated hour in market A (seed {args.seed}): an example, not a comparison")
    fig.tight_layout()
    path = Path(args.out) / "figures" / "simulation_example.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
