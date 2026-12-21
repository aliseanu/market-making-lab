"""Cleaning of raw quotes and trades.

All functions are pure: they take a DataFrame and return a new one, plus a
log of how many rows each rule removed. Nothing is filled in or interpolated:
we only drop rows that are clearly invalid, and we report how many.

Order of the rules matters for the counts: each row is counted under the
first rule that removes it.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

US_PER_SECOND = 1_000_000
US_PER_DAY = 86_400 * US_PER_SECOND


@dataclass
class CleaningLog:
    rows_in: int
    removed: dict[str, int] = field(default_factory=dict)
    info: dict[str, int] = field(default_factory=dict)  # counted, but not removed

    @property
    def rows_out(self) -> int:
        return self.rows_in - sum(self.removed.values())

    def to_dict(self) -> dict:
        return {"rows_in": self.rows_in, "rows_out": self.rows_out,
                "removed": dict(self.removed), "info": dict(self.info)}


def day_bounds_us(day: dt.date) -> tuple[int, int]:
    """Start (inclusive) and end (exclusive) of a UTC day, in microseconds."""
    start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc)
    start_us = int(start.timestamp()) * US_PER_SECOND
    return start_us, start_us + US_PER_DAY


def _drop(df: pd.DataFrame, bad: pd.Series, name: str, log: CleaningLog) -> pd.DataFrame:
    """Remove rows where `bad` is True and record how many under `name`."""
    log.removed[name] = int(bad.sum())
    return df.loc[~bad]


def _count_out_of_order(timestamps: pd.Series) -> int:
    """How many rows have a smaller timestamp than the row before them."""
    return int((timestamps.diff() < 0).sum())


# --------------------------------------------------------------------- ticks

def infer_tick_size(prices: np.ndarray, decimals: int = 10) -> float:
    """Smallest price step seen in the data.

    Bid and ask are usually one tick apart, so the set of all quoted prices
    contains neighbouring ticks; the smallest positive difference is the tick.
    We then check that every price is a whole multiple of it.
    """
    prices = np.asarray(prices, dtype=float)
    unique = np.unique(np.round(prices, decimals))
    steps = np.diff(unique)
    steps = steps[steps > 0]
    if steps.size == 0:
        raise ValueError("need at least two different prices to infer the tick size")
    tick = float(np.round(steps.min(), decimals))
    to_ticks(prices, tick)  # raises if some price is off the grid
    return tick


def to_ticks(prices: np.ndarray, tick: float, tol: float = 1e-6) -> np.ndarray:
    """Convert prices to integer tick counts; fail if a price is off the grid.

    Working in integer ticks avoids float problems such as
    0.1 + 0.2 != 0.3 when we later compare or subtract prices.
    """
    ratio = np.asarray(prices, dtype=float) / tick
    rounded = np.round(ratio)
    worst = float(np.max(np.abs(ratio - rounded))) if ratio.size else 0.0
    if worst > tol:
        raise ValueError(f"price not a multiple of tick {tick} (off by {worst:.2e} ticks)")
    return rounded.astype(np.int64)


# -------------------------------------------------------------------- quotes

QUOTE_VALUES = ["bid_price", "bid_amount", "ask_price", "ask_amount"]


def clean_quotes(df: pd.DataFrame, day: dt.date,
                 max_relative_spread: float = 0.01) -> tuple[pd.DataFrame, CleaningLog]:
    """Clean one day of top-of-book quotes.

    Rules, in order:
      outside_day        exchange timestamp not inside [00:00, 24:00) UTC of `day`
      missing            a price or amount is NaN
      non_positive       a price or amount is <= 0
      crossed_or_locked  bid >= ask (impossible in a valid book)
      too_wide           (ask - bid) / mid > max_relative_spread (default 1 %)
      duplicate          exact copy of an earlier row
    """
    log = CleaningLog(rows_in=len(df))
    log.info["out_of_order"] = _count_out_of_order(df["timestamp"])

    start, end = day_bounds_us(day)
    df = _drop(df, ~df["timestamp"].between(start, end - 1), "outside_day", log)
    df = _drop(df, df[QUOTE_VALUES].isna().any(axis=1), "missing", log)
    df = _drop(df, (df[QUOTE_VALUES] <= 0).any(axis=1), "non_positive", log)
    df = _drop(df, df["bid_price"] >= df["ask_price"], "crossed_or_locked", log)
    mid = (df["bid_price"] + df["ask_price"]) / 2
    df = _drop(df, (df["ask_price"] - df["bid_price"]) / mid > max_relative_spread, "too_wide", log)

    # Stable sort ("mergesort") keeps the file order for equal timestamps.
    df = df.sort_values(["timestamp", "local_timestamp"], kind="mergesort")
    df = _drop(df, df.duplicated(subset=["timestamp", *QUOTE_VALUES]), "duplicate", log)
    return df.reset_index(drop=True), log


def add_quote_columns(df: pd.DataFrame, tick: float) -> pd.DataFrame:
    """Add derived columns: integer ticks, mid price and spread."""
    out = df.copy()
    out["bid_ticks"] = to_ticks(out["bid_price"].to_numpy(), tick)
    out["ask_ticks"] = to_ticks(out["ask_price"].to_numpy(), tick)
    out["spread_ticks"] = out["ask_ticks"] - out["bid_ticks"]
    out["mid"] = (out["bid_price"] + out["ask_price"]) / 2
    return out


# -------------------------------------------------------------------- trades

def clean_trades(df: pd.DataFrame, day: dt.date, tick: float) -> tuple[pd.DataFrame, CleaningLog]:
    """Clean one day of trades and add `sign` (+1 buyer-initiated, -1 seller-initiated).

    Rules, in order:
      outside_day, missing, non_positive (as for quotes)
      bad_side       side is not "buy" or "sell"
      duplicate_id   trade id seen before (exchange sent it twice)
    """
    log = CleaningLog(rows_in=len(df))
    log.info["out_of_order"] = _count_out_of_order(df["timestamp"])

    start, end = day_bounds_us(day)
    values = ["price", "amount"]
    df = _drop(df, ~df["timestamp"].between(start, end - 1), "outside_day", log)
    df = _drop(df, df[values].isna().any(axis=1), "missing", log)
    df = _drop(df, (df[values] <= 0).any(axis=1), "non_positive", log)
    df = _drop(df, ~df["side"].isin(["buy", "sell"]), "bad_side", log)

    df = df.sort_values(["timestamp", "id"], kind="mergesort")
    df = _drop(df, df["id"].duplicated(), "duplicate_id", log)

    df = df.reset_index(drop=True)
    df["sign"] = np.where(df["side"] == "buy", 1, -1).astype(np.int8)
    df["price_ticks"] = to_ticks(df["price"].to_numpy(), tick)
    return df, log


# ---------------------------------------------------------------------- gaps

def find_gaps(timestamps_us: pd.Series, min_gap_seconds: float) -> pd.DataFrame:
    """List periods without any update that last at least `min_gap_seconds`.

    Gaps are only reported, never filled: filling would invent data.
    """
    ts = timestamps_us.to_numpy()
    if ts.size < 2:
        return pd.DataFrame({"start_us": [], "end_us": [], "seconds": []})
    gap_seconds = np.diff(ts) / US_PER_SECOND
    idx = np.flatnonzero(gap_seconds >= min_gap_seconds)
    return pd.DataFrame({"start_us": ts[idx], "end_us": ts[idx + 1], "seconds": gap_seconds[idx]})
