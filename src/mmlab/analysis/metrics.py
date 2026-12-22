"""Performance metrics of one run, and mean +/- standard error across runs."""

from __future__ import annotations

import numpy as np


def standard_error(values: np.ndarray) -> float:
    """SE of the mean of INDEPENDENT values: sd / sqrt(n).

    It measures how uncertain the average is, not how much single runs vary.
    """
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1) / np.sqrt(values.size))


def max_drawdown(equity: np.ndarray) -> float:
    """Largest fall from a previous high: max over t of (highest equity so far - equity now)."""
    equity = np.asarray(equity, dtype=float)
    return float(np.max(np.maximum.accumulate(equity) - equity))


def sharpe_ratio(equity: np.ndarray, steps_per_interval: int) -> float:
    """Sharpe ratio for the length of the run, from PnL per interval (e.g. per minute).

        mean(interval PnL) / sd(interval PnL) * sqrt(number of intervals)

    PnL instead of returns, because a market maker has no natural invested capital.
    The sqrt scaling assumes uncorrelated intervals. We do NOT scale up to a day or a
    year: one simulated hour says nothing about overnight risk or changing markets.
    """
    pnl = np.diff(np.asarray(equity, dtype=float)[::steps_per_interval])
    sd = pnl.std(ddof=1)
    return float(pnl.mean() / sd * np.sqrt(pnl.size)) if sd > 0 else float("nan")
