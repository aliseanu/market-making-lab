import gzip

import pytest

from mmlab.data.loader import read_quotes, read_trades

QUOTES_CSV = (
    "exchange,symbol,timestamp,local_timestamp,ask_amount,ask_price,bid_price,bid_amount\n"
    "binance-futures,LINKUSDT,1793491200133000,1793491200135613,1190.57,11.653,11.652,988.44\n"
    "binance-futures,LINKUSDT,1793491200161000,1793491200163131,,11.653,11.652,988.44\n"
)

TRADES_CSV = (
    "exchange,symbol,timestamp,local_timestamp,id,side,price,amount\n"
    "binance-futures,LINKUSDT,1793491200016000,1793491200019117,1630999995,buy,11.653,3.16\n"
)


def _write_gz(path, text):
    with gzip.open(path, "wt") as f:
        f.write(text)


def test_read_quotes_dtypes_and_empty_cell(tmp_path):
    path = tmp_path / "q.csv.gz"
    _write_gz(path, QUOTES_CSV)
    df = read_quotes(path)
    assert len(df) == 2
    assert df["timestamp"].dtype == "int64"
    assert df["bid_price"].dtype == "float64"
    assert df["ask_amount"].isna().sum() == 1  # empty cell -> NaN, removed later by cleaning


def test_read_trades(tmp_path):
    path = tmp_path / "t.csv.gz"
    _write_gz(path, TRADES_CSV)
    df = read_trades(path)
    assert df.loc[0, "side"] == "buy"
    assert df["id"].dtype == "int64"


def test_missing_column_fails_loudly(tmp_path):
    path = tmp_path / "bad.csv.gz"
    _write_gz(path, "exchange,symbol,timestamp\nx,y,1\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_quotes(path)
