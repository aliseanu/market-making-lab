"""Read raw Tardis.dev CSV files into pandas DataFrames with fixed dtypes.

Fixed dtypes matter: if pandas guessed them, a file with one odd value could
silently turn a price column into strings. Here a wrong file fails loudly.

Timestamps are integers in microseconds since 1970-01-01 UTC:
  timestamp        = time set by the exchange
  local_timestamp  = time the message arrived at Tardis' recorder
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

QUOTE_COLUMNS = {
    "exchange": "string",
    "symbol": "string",
    "timestamp": "int64",
    "local_timestamp": "int64",
    "ask_amount": "float64",
    "ask_price": "float64",
    "bid_price": "float64",
    "bid_amount": "float64",
}

TRADE_COLUMNS = {
    "exchange": "string",
    "symbol": "string",
    "timestamp": "int64",
    "local_timestamp": "int64",
    "id": "int64",
    "side": "string",  # side of the aggressor (taker): "buy" or "sell"
    "price": "float64",
    "amount": "float64",
}


def _read(path: str | Path, columns: dict[str, str]) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    missing = set(columns) - set(header)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    # Price/amount columns are read as float so that empty cells become NaN
    # (cleaning removes them later) instead of crashing the reader.
    return pd.read_csv(path, usecols=list(columns), dtype=columns)


def read_quotes(path: str | Path) -> pd.DataFrame:
    """Top-of-book updates: best bid/ask price and size."""
    return _read(path, QUOTE_COLUMNS)


def read_trades(path: str | Path) -> pd.DataFrame:
    """Individual trades with aggressor side."""
    return _read(path, TRADE_COLUMNS)
