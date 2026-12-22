"""Run every scenario and strategy over many seeds, in parallel.

The result is a table with one row per (scenario, strategy, seed). Both
strategies of a scenario use the same seed and therefore the same price path.
All money values are converted to base ticks.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from mmlab.analysis.markout import mean_markouts
from mmlab.analysis.metrics import max_drawdown, sharpe_ratio
from mmlab.fairvalue.models import MicropriceModel
from mmlab.scenarios import build_scenario

MARKOUT_STEPS = 15
STEPS_PER_INTERVAL = 60  # Sharpe ratio from PnL per minute (dt = 1 s)


def run_seed(job: tuple[dict, str, int]) -> list[dict]:
    """One seed in one scenario, both strategies."""
    cfg, key, seed = job
    scenario = build_scenario(cfg, key)
    m = scenario.tick_multiple
    limit = int(cfg["strategy"]["max_inventory"])
    rows = []
    for strategy in scenario.strategies:
        r = scenario.run(strategy, MicropriceModel(), seed)
        rows.append({
            "scenario": key, "label": scenario.label, "strategy": strategy.name, "seed": seed,
            "fills": len(r.fills), "pnl": r.pnl * m, "spread_pnl": r.spread_pnl * m,
            "inventory_pnl": r.inventory_pnl * m,
            "sharpe": sharpe_ratio(r.equity, STEPS_PER_INTERVAL),
            "max_drawdown": max_drawdown(r.equity) * m,
            "mean_abs_q": np.abs(r.inventory).mean(),
            "markout": mean_markouts(r, MARKOUT_STEPS) * m,
            # share of time at each inventory level -limit .. +limit
            "inventory_share": np.bincount(r.inventory.astype(int) + limit, minlength=2 * limit + 1) / r.t.size,
        })
    return rows


def run_monte_carlo(cfg: dict, seeds: Iterable[int], workers: int) -> pd.DataFrame:
    jobs = [(cfg, key, seed) for key in cfg["scenarios"] for seed in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame([row for rows in pool.map(run_seed, jobs, chunksize=10) for row in rows])
