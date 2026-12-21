"""Download daily CSV files from the Tardis.dev public datasets endpoint.

Only the first day of each month is free without an API key, so this module
refuses any other day. Raw files are never committed to git (see .gitignore).

URL scheme (one gzip-compressed CSV per exchange, data type, day and symbol):
    https://datasets.tardis.dev/v1/{exchange}/{data_type}/{YYYY}/{MM}/{DD}/{symbol}.csv.gz
The server answers with a 302 redirect to a signed storage URL; urllib follows it.
"""

from __future__ import annotations

import datetime as dt
import urllib.request
from pathlib import Path

BASE_URL = "https://datasets.tardis.dev/v1"
FREE_DAY_OF_MONTH = 1
CHUNK_BYTES = 1 << 20  # read the response in 1 MiB pieces


def dataset_url(exchange: str, data_type: str, day: dt.date, symbol: str) -> str:
    """Build the download URL for one daily file."""
    if day.day != FREE_DAY_OF_MONTH:
        raise ValueError(f"{day} is not the first day of a month (not free on Tardis.dev)")
    return f"{BASE_URL}/{exchange}/{data_type}/{day:%Y/%m/%d}/{symbol}.csv.gz"


def raw_path(root: Path, exchange: str, data_type: str, day: dt.date, symbol: str) -> Path:
    """Where a raw file lives on disk, e.g. data/raw/binance-futures/quotes/BTCUSDT/2026-11-01.csv.gz"""
    return Path(root) / exchange / data_type / symbol / f"{day:%Y-%m-%d}.csv.gz"


def download_file(url: str, dest: Path, timeout: float = 60.0) -> int:
    """Download `url` to `dest` and return the number of bytes written.

    - Skips the download (returns 0) if `dest` already exists and is not empty.
    - Writes to a temporary `.part` file first and renames it only when the
      size matches the server's Content-Length. An interrupted download
      therefore never leaves a broken file under the final name.
    """
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")

    request = urllib.request.Request(url, headers={"User-Agent": "mmlab-downloader"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        expected = int(response.headers.get("Content-Length", -1))
        written = 0
        with open(tmp, "wb") as f:
            while chunk := response.read(CHUNK_BYTES):
                f.write(chunk)
                written += len(chunk)

    if written == 0 or (expected >= 0 and written != expected):
        tmp.unlink(missing_ok=True)
        raise IOError(f"incomplete download of {url}: got {written} bytes, expected {expected}")

    tmp.replace(dest)
    return written
