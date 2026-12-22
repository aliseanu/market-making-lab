"""Run both strategies once in one market (same seed, same price path) and plot the result.

This is an illustration of ONE random path, not evidence that one strategy is
better. The statistical comparison over many seeds follows in a later step.

Usage:
    python scripts/run_simulation.py [--scenario A] [--seed 1] [--config configs/simulation.toml] [--out reports]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mmlab.fairvalue.models import MicropriceModel
from mmlab.plots import INK, INK_SECONDARY, REFERENCE, SERIES, plt, style, title
from mmlab.scenarios import build_scenario, load_simulation_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="A", help="A, B, C1 or C2")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--config", default="configs/simulation.toml")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    scenario = build_scenario(load_simulation_config(args.config), args.scenario)
    m = scenario.tick_multiple  # report everything in base ticks
    results = {s.name: scenario.run(s, MicropriceModel(), args.seed) for s in scenario.strategies}

    print(f"{scenario.label}, seed {args.seed}, half spread at zero inventory "
          f"{scenario.strategies[0].half_spread * m:.2f} base ticks")
    print(f"{'strategy':<20}{'fills':>7}{'PnL':>9}{'spread':>9}{'inventory':>11}{'mean |q|':>10}{'max |q|':>9}")
    for name, r in results.items():
        q = np.abs(r.inventory)
        print(f"{name:<20}{len(r.fills):>7}{r.pnl * m:>9.1f}{r.spread_pnl * m:>9.1f}{r.inventory_pnl * m:>11.1f}"
              f"{q.mean():>10.1f}{q.max():>9.0f}")

    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    mid = next(iter(results.values())).mid * m
    axes[0].plot(np.arange(mid.size) / 60, mid - mid[0], color=INK_SECONDARY, linewidth=1)
    axes[0].set_title("Mid price, change since start (ticks), same path for both", fontsize=10, color=INK, loc="left")
    for color, (name, r) in zip(SERIES, results.items()):
        axes[1].plot(r.t / 60, r.inventory, color=color, linewidth=1.2, label=name)
        axes[2].plot(r.t / 60, r.equity * m, color=color, linewidth=1.5, label=name)
    axes[1].set_title("Inventory (units)", fontsize=10, color=INK, loc="left")
    axes[2].set_title("Equity, marked to mid (ticks x units)", fontsize=10, color=INK, loc="left")
    for ax in axes:
        style(ax)
        ax.axhline(0, color=REFERENCE, linewidth=0.8)
        ax.set_xlim(0, mid.size / 60)
    axes[2].legend(fontsize=9, frameon=False, labelcolor=INK, loc="upper left")
    axes[2].set_xlabel("minutes", color=INK_SECONDARY, fontsize=9)
    title(fig, f"One simulated hour in market {scenario.label} (seed {args.seed}): an example, not a comparison")
    fig.tight_layout()
    path = Path(args.out) / "figures" / f"simulation_example_{scenario.key}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
