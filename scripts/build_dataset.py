"""Clean the raw CSV files and store them as Parquet, one file per symbol, day and type.

Output per symbol and day:
    data/processed/{symbol}/{date}_quotes.parquet
    data/processed/{symbol}/{date}_trades.parquet
    data/processed/{symbol}/{date}_meta.json   (tick size, cleaning log, gaps, latency)

Usage:
    python scripts/build_dataset.py [--config configs/data.toml] [--raw data/raw] [--out data/processed]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mmlab.config import load_data_config
from mmlab.data.cleaning import (
    add_quote_columns,
    clean_quotes,
    clean_trades,
    find_gaps,
    infer_tick_size,
)
from mmlab.data.download import raw_path
from mmlab.data.loader import read_quotes, read_trades

GAP_SECONDS = 5.0  # report quote gaps at least this long


def latency_ms(df: pd.DataFrame) -> dict[str, float]:
    """Delay between exchange time and arrival at the recorder, in milliseconds."""
    delay = (df["local_timestamp"] - df["timestamp"]) / 1000
    return {"median": float(delay.median()), "p99": float(delay.quantile(0.99))}


def process_day(cfg, symbol: str, day, raw_root: Path, out_dir: Path) -> dict:
    quotes_raw = read_quotes(raw_path(raw_root, cfg.exchange, "quotes", day, symbol))
    trades_raw = read_trades(raw_path(raw_root, cfg.exchange, "trades", day, symbol))

    quotes, quote_log = clean_quotes(quotes_raw, day)
    # Infer the tick only from cleaned quotes, so a broken row cannot distort it.
    tick = infer_tick_size(np.concatenate([quotes["bid_price"], quotes["ask_price"]]))
    quotes = add_quote_columns(quotes, tick)
    trades, trade_log = clean_trades(trades_raw, day, tick)
    gaps = find_gaps(quotes["timestamp"], GAP_SECONDS)

    out_dir.mkdir(parents=True, exist_ok=True)
    quotes.drop(columns=["exchange", "symbol"]).to_parquet(out_dir / f"{day}_quotes.parquet", index=False)
    trades.drop(columns=["exchange", "symbol"]).to_parquet(out_dir / f"{day}_trades.parquet", index=False)

    meta = {
        "exchange": cfg.exchange,
        "symbol": symbol,
        "date": str(day),
        "tick_size": tick,
        "quotes": quote_log.to_dict(),
        "trades": trade_log.to_dict(),
        "quote_gaps": {"min_seconds": GAP_SECONDS, "count": len(gaps),
                       "longest_seconds": float(gaps["seconds"].max()) if len(gaps) else 0.0},
        "latency_ms": {"quotes": latency_ms(quotes), "trades": latency_ms(trades)},
    }
    (out_dir / f"{day}_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.toml")
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    for symbol in cfg.symbols:
        ticks = set()
        for day in cfg.dates:
            meta = process_day(cfg, symbol, day, Path(args.raw), Path(args.out) / symbol)
            ticks.add(meta["tick_size"])
            q, t = meta["quotes"], meta["trades"]
            print(f"{symbol:<9} {day}  tick={meta['tick_size']:<6} "
                  f"quotes {q['rows_out']:>9,}/{q['rows_in']:>9,}  "
                  f"trades {t['rows_out']:>9,}/{t['rows_in']:>9,}  "
                  f"gaps>={GAP_SECONDS:.0f}s: {meta['quote_gaps']['count']}")
        if len(ticks) > 1:
            print(f"WARNING: tick size of {symbol} changed between days: {sorted(ticks)}")


if __name__ == "__main__":
    main()
