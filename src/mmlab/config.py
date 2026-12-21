"""Load the data configuration (configs/data.toml) into a typed object."""

from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    exchange: str
    symbols: tuple[str, ...]
    data_types: tuple[str, ...]
    dates: tuple[dt.date, ...]
    split: dict[str, tuple[dt.date, ...]]


def _parse_dates(values: list[str]) -> tuple[dt.date, ...]:
    return tuple(dt.date.fromisoformat(v) for v in values)


def load_data_config(path: str | Path) -> DataConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    dates = _parse_dates(raw["dates"])
    split = {name: _parse_dates(days) for name, days in raw["split"].items()}

    # Every split day must be a downloaded day, and no day may be in two splits.
    split_days = [d for days in split.values() for d in days]
    if len(split_days) != len(set(split_days)):
        raise ValueError("a date appears in more than one split")
    if not set(split_days) <= set(dates):
        raise ValueError("split contains dates that are not in 'dates'")

    return DataConfig(
        exchange=raw["exchange"],
        symbols=tuple(raw["symbols"]),
        data_types=tuple(raw["data_types"]),
        dates=dates,
        split=split,
    )
