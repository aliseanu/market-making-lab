import datetime as dt
from pathlib import Path

import pytest

from mmlab.data.download import dataset_url, download_file, raw_path


def test_dataset_url_format():
    url = dataset_url("binance-futures", "quotes", dt.date(2026, 11, 1), "BTCUSDT")
    assert url == "https://datasets.tardis.dev/v1/binance-futures/quotes/2026/11/01/BTCUSDT.csv.gz"


def test_dataset_url_rejects_non_free_day():
    with pytest.raises(ValueError):
        dataset_url("binance-futures", "quotes", dt.date(2026, 11, 2), "BTCUSDT")


def test_raw_path_layout():
    p = raw_path(Path("data/raw"), "binance-futures", "trades", dt.date(2026, 9, 1), "LINKUSDT")
    assert p == Path("data/raw/binance-futures/trades/LINKUSDT/2026-09-01.csv.gz")


def test_download_skips_existing_file(tmp_path):
    dest = tmp_path / "existing.csv.gz"
    dest.write_bytes(b"already here")
    # The URL is never contacted because the file exists; no network needed.
    assert download_file("http://invalid.invalid/x", dest) == 0
    assert dest.read_bytes() == b"already here"
