"""Download all raw files listed in configs/data.toml into data/raw/.

Usage:
    python scripts/download_data.py [--config configs/data.toml] [--out data/raw]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mmlab.config import load_data_config
from mmlab.data.download import dataset_url, download_file, raw_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.toml")
    parser.add_argument("--out", default="data/raw")
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    total = 0
    for day in cfg.dates:
        for data_type in cfg.data_types:
            for symbol in cfg.symbols:
                url = dataset_url(cfg.exchange, data_type, day, symbol)
                dest = raw_path(Path(args.out), cfg.exchange, data_type, day, symbol)
                n = download_file(url, dest)
                status = "skipped (exists)" if n == 0 else f"{n / 1e6:.1f} MB"
                print(f"{day} {data_type:<6} {symbol:<9} {status}")
                total += n
    print(f"done, downloaded {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
