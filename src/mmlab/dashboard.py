"""Calculations behind app/dashboard.py, kept free of Streamlit so they can be tested.

The dashboard uses the same markets, strategies and metrics as the reports. It only
changes numbers in the config.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from mmlab.analysis.markout import mean_markouts
from mmlab.analysis.metrics import max_drawdown
from mmlab.analysis.montecarlo import run_seed
from mmlab.fairvalue.models import MicropriceModel
from mmlab.scenarios import build_scenario

REAL = "LINK"       # key of the market calibrated to real data
MARKOUT_SECONDS = 10


def add_calibrated_market(cfg: dict, calibration: dict) -> dict:
    """Copy of the config with the market fitted to real data as an extra scenario."""
    new = copy.deepcopy(cfg)
    new["scenarios"][REAL] = {"label": "Calibrated to LINKUSDT", **calibration["markets"]["calibrated B"]}
    return new


def adjust(cfg: dict, key: str, gamma: float, half_spread: float | None = None,
           informed_share: float | None = None) -> dict:
    """Copy of the config with the slider values. half_spread = None uses the formula."""
    new = copy.deepcopy(cfg)
    new["strategy"]["gamma"] = gamma
    if half_spread is not None:
        new["strategy"]["half_spread"] = half_spread
    if informed_share is not None:
        new["scenarios"][key]["informed_share"] = informed_share
    return new


def quoted_half_spread(cfg: dict, key: str) -> float:
    """Half spread of both strategies at zero inventory, in base ticks, before rounding."""
    scenario = build_scenario(cfg, key)
    return scenario.strategies[0].half_spread * scenario.tick_multiple


def one_hour(cfg: dict, key: str, seed: int) -> dict[str, dict]:
    """Run both strategies on the same simulated hour. All prices and money in base ticks."""
    scenario = build_scenario(cfg, key)
    m = scenario.tick_multiple
    out = {}
    for strategy in scenario.strategies:
        r = scenario.run(strategy, MicropriceModel(), seed)
        markout = mean_markouts(r, MARKOUT_SECONDS) * m
        out[strategy.name] = {
            "series": pd.DataFrame({"minute": r.t / 60, "mid": r.mid * m, "inventory": r.inventory, "PnL": r.equity * m}),
            "fills": pd.DataFrame([(f.t / 60, f.side, f.price * m) for f in r.fills], columns=["minute", "side", "price"]),
            "markout": pd.DataFrame({"seconds": np.arange(MARKOUT_SECONDS + 1), "markout": markout}),
            "metrics": {"pnl": r.pnl * m, "max_drawdown": max_drawdown(r.equity) * m, "fills": len(r.fills),
                        "markout": markout[-1]},
        }
    return out


def many_hours(cfg: dict, key: str, seeds: range) -> pd.DataFrame:
    """PnL of both strategies in many simulated hours: one row per seed, one column per strategy."""
    rows = [row for seed in seeds for row in run_seed((cfg, key, seed))]
    return pd.DataFrame(rows).pivot(index="seed", columns="strategy", values="pnl")
