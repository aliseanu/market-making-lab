"""Features and labels for the fair-value models, sampled on a regular clock grid.

Look-ahead rule
---------------
The feature row for grid time t uses only the last quote with timestamp <= t.
The labels y_{h}s (mid at t+h minus mid at t) are the ONLY columns that look
into the future, and they are never used as model inputs.

Units
-----
Prices are in ticks (integers from the cleaning step), so mid and labels are
in ticks too (a mid can end in .5 when the spread is an odd number of ticks).

The feature x
-------------
x = microprice - mid = (imbalance - 0.5) * spread, in ticks.
If the microprice were exactly right, E[y | x] = x, i.e. a regression of y on x
would give alpha = 0 and beta = 1. That makes the microprice a special case of
the regression and the estimated beta directly interpretable.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from mmlab.data.cleaning import US_PER_SECOND, day_bounds_us


def asof_index(quote_ts: np.ndarray, times: np.ndarray) -> np.ndarray:
    """For each time, the index of the last quote with timestamp <= time (-1 if none).

    `quote_ts` must be sorted. searchsorted(side="right") returns the first
    position whose timestamp is > time; one step back is the last one <= time.
    A quote stamped exactly at `time` therefore counts as known at `time`.
    """
    return np.searchsorted(quote_ts, times, side="right") - 1


def imbalance(bid_size: np.ndarray, ask_size: np.ndarray) -> np.ndarray:
    """Queue imbalance I = Q_bid / (Q_bid + Q_ask), between 0 and 1."""
    bid_size = np.asarray(bid_size, dtype=float)
    ask_size = np.asarray(ask_size, dtype=float)
    return bid_size / (bid_size + ask_size)


def microprice(bid: np.ndarray, ask: np.ndarray, bid_size: np.ndarray, ask_size: np.ndarray) -> np.ndarray:
    """Microprice = I * ask + (1 - I) * bid.

    Large bid queue (I near 1) -> the ask queue is more likely to be eaten
    first -> price more likely to tick up -> fair value moves towards the ask.
    """
    i = imbalance(bid_size, ask_size)
    return i * np.asarray(ask, dtype=float) + (1 - i) * np.asarray(bid, dtype=float)


def label_name(horizon_s: float) -> str:
    return f"y_{horizon_s:g}s"


def build_features(quotes: pd.DataFrame, day: dt.date, step_s: float = 1.0,
                   horizons_s: tuple[float, ...] = (1, 5, 10)) -> pd.DataFrame:
    """Sample the book every `step_s` seconds of `day` and attach future mid changes.

    Columns:
      t_us          grid time
      quote_ts_us   timestamp of the quote used (always <= t_us)
      mid_ticks     mid price in ticks at t
      spread_ticks  spread in ticks at t
      imbalance     Q_bid / (Q_bid + Q_ask) at t
      x             microprice - mid, in ticks
      y_{h}s        mid(t + h) - mid(t), in ticks; NaN if t + h is past the end of the day
    """
    start, end = day_bounds_us(day)
    grid = np.arange(start, end, int(step_s * US_PER_SECOND), dtype=np.int64)

    ts = quotes["timestamp"].to_numpy()
    if np.any(np.diff(ts) < 0):
        raise ValueError("quotes must be sorted by timestamp")
    bid_ticks = quotes["bid_ticks"].to_numpy()
    ask_ticks = quotes["ask_ticks"].to_numpy()
    mid_all = (bid_ticks + ask_ticks) / 2

    idx = asof_index(ts, grid)
    known = idx >= 0                     # drop grid points before the first quote
    grid, idx = grid[known], idx[known]

    spread = (ask_ticks - bid_ticks)[idx]
    imb = imbalance(quotes["bid_amount"].to_numpy()[idx], quotes["ask_amount"].to_numpy()[idx])
    out = pd.DataFrame({
        "t_us": grid,
        "quote_ts_us": ts[idx],
        "mid_ticks": mid_all[idx],
        "spread_ticks": spread,
        "imbalance": imb,
        "x": (imb - 0.5) * spread,
    })

    for h in horizons_s:
        future = grid + int(h * US_PER_SECOND)
        y = mid_all[asof_index(ts, future)] - out["mid_ticks"].to_numpy()
        # Labels must not reach into the next day (that day may be in another split).
        y = np.where(future < end, y, np.nan)
        out[label_name(h)] = y
    return out
