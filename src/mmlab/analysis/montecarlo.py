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
from mmlab.fairvalue.models import MicropriceModel, MidModel
from mmlab.scenarios import build_scenario

MARKOUT_STEPS = 15
STEPS_PER_INTERVAL = 60  # Sharpe ratio from PnL per minute (dt = 1 s)


FAIR_VALUES = {"mid": MidModel, "microprice": MicropriceModel}


def run_seed(job: tuple) -> list[dict]:
    """One seed in one scenario. job = (config, scenario key, seed[, strategy names])."""
    cfg, key, seed, *only = job
    fv_model = FAIR_VALUES[cfg["strategy"].get("fair_value", "microprice")]()
    scenario = build_scenario(cfg, key)
    m = scenario.tick_multiple
    limit = int(cfg["strategy"]["max_inventory"])
    rows = []
    for strategy in scenario.strategies:
        if only and strategy.name not in only[0]:
            continue
        r = scenario.run(strategy, fv_model, seed)
        rows.append({
            "scenario": key, "label": scenario.label, "strategy": strategy.name, "seed": seed,
            "fills": len(r.fills), "pnl": r.pnl * m, "spread_pnl": r.spread_pnl * m,
            "inventory_pnl": r.inventory_pnl * m,
            "sharpe": sharpe_ratio(r.equity, STEPS_PER_INTERVAL),
            "max_drawdown": max_drawdown(r.equity) * m,
            "mean_width": r.mean_width * m,
            "mean_abs_q": np.abs(r.inventory).mean(),
            "markout": mean_markouts(r, MARKOUT_STEPS) * m,
            # share of time at each inventory level -limit .. +limit
            "inventory_share": np.bincount(r.inventory.astype(int) + limit, minlength=2 * limit + 1) / r.t.size,
        })
    return rows


def run_jobs(jobs: list[tuple], workers: int) -> list[list[dict]]:
    """Run many jobs in parallel; results come back in the order of the jobs."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_seed, jobs, chunksize=10))


def run_monte_carlo(cfg: dict, seeds: Iterable[int], workers: int) -> pd.DataFrame:
    jobs = [(cfg, key, seed) for key in cfg["scenarios"] for seed in seeds]
    return pd.DataFrame([row for rows in run_jobs(jobs, workers) for row in rows])
