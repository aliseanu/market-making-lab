"""Descriptive statistics of a cleaned day of data (used by the data report)."""

from __future__ import annotations

import numpy as np
import pandas as pd

US_PER_MINUTE = 60 * 1_000_000


def quote_durations_us(timestamps_us: pd.Series, end_us: int) -> np.ndarray:
    """How long each quote was the valid book state.

    A quote is valid from its own timestamp until the next quote arrives;
    the last quote of the day is valid until `end_us` (midnight).
    """
    ts = timestamps_us.to_numpy()
    nxt = np.append(ts[1:], end_us)
    return nxt - ts


def time_weighted_spread_share(quotes: pd.DataFrame, end_us: int, max_bucket: int = 5) -> pd.Series:
    """Share of the day's (covered) time the spread was 1, 2, ... ticks wide.

    Why time-weighted? Counting updates over-weights hectic moments with many
    updates. For a market maker the question is: "if I look at the book at a
    random moment, how wide is the spread?" - that is the time-weighted share.
    Spreads >= max_bucket are grouped into the last bucket ("5+").
    Time before the first quote of the day is not covered and not counted.
    """
    durations = quote_durations_us(quotes["timestamp"], end_us)
    buckets = np.minimum(quotes["spread_ticks"].to_numpy(), max_bucket)
    total = durations.sum()
    shares = {b: durations[buckets == b].sum() / total for b in range(1, max_bucket + 1)}
    labels = [str(b) for b in range(1, max_bucket)] + [f"{max_bucket}+"]
    return pd.Series(list(shares.values()), index=labels, name="share_of_time")


def counts_per_minute(timestamps_us: pd.Series, start_us: int) -> np.ndarray:
    """Number of events in each of the 1440 minutes of the day."""
    minute = (timestamps_us.to_numpy() - start_us) // US_PER_MINUTE
    return np.bincount(minute, minlength=1440)[:1440]
