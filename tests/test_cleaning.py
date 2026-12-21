import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mmlab.data.cleaning import (
    add_quote_columns,
    clean_quotes,
    clean_trades,
    day_bounds_us,
    find_gaps,
    infer_tick_size,
    to_ticks,
)

DAY = dt.date(2026, 11, 1)
START, END = day_bounds_us(DAY)
S = 1_000_000  # one second in microseconds


def quote(ts, bid, ask, bid_amt=1.0, ask_amt=1.0):
    return {"exchange": "x", "symbol": "LINKUSDT", "timestamp": ts, "local_timestamp": ts + 2_000,
            "ask_amount": ask_amt, "ask_price": ask, "bid_price": bid, "bid_amount": bid_amt}


def trade(ts, trade_id, side, price=11.653, amount=1.0):
    return {"exchange": "x", "symbol": "LINKUSDT", "timestamp": ts, "local_timestamp": ts + 2_000,
            "id": trade_id, "side": side, "price": price, "amount": amount}


# ------------------------------------------------------------------- day bounds

def test_day_bounds_match_real_file():
    # In the real 2026-11-01 file, the first trade is at 1793491200016000,
    # i.e. 16 ms after midnight UTC.
    assert START == 1_793_491_200_000_000
    assert END - START == 86_400 * S


# ------------------------------------------------------------------------ ticks

def test_infer_tick_size_small_prices():
    assert infer_tick_size(np.array([11.652, 11.653, 11.655])) == 0.001


def test_infer_tick_size_large_prices():
    # Large prices make float differences inexact (100000.1 - 100000.0 != 0.1 exactly).
    assert infer_tick_size(np.array([100000.0, 100000.1, 100000.3])) == 0.1


def test_infer_tick_size_off_grid_raises():
    # Steps are 0.005 and 0.007, so the inferred tick is 0.005,
    # but 1.012 / 0.005 = 202.4 is not a whole number -> must fail.
    with pytest.raises(ValueError):
        infer_tick_size(np.array([1.000, 1.005, 1.012]))


def test_to_ticks_exact_integers():
    assert to_ticks(np.array([11.652, 11.653]), 0.001).tolist() == [11652, 11653]


def test_to_ticks_rejects_off_grid_price():
    with pytest.raises(ValueError):
        to_ticks(np.array([11.6525]), 0.001)


# ----------------------------------------------------------------------- quotes

def test_clean_quotes_each_rule_removes_its_row():
    rows = [
        quote(START - 1, 11.652, 11.653),        # outside_day (before midnight)
        quote(START + 1 * S, 11.652, 11.653),    # valid
        quote(START + 2 * S, np.nan, 11.653),    # missing
        quote(START + 3 * S, 11.652, 11.653, bid_amt=0.0),  # non_positive
        quote(START + 4 * S, 11.653, 11.653),    # crossed_or_locked (locked)
        quote(START + 5 * S, 11.654, 11.653),    # crossed_or_locked (crossed)
        quote(START + 6 * S, 11.000, 11.653),    # too_wide (~5.8 %)
        quote(START + 7 * S, 11.652, 11.654),    # valid
        quote(START + 7 * S, 11.652, 11.654),    # duplicate
        quote(END, 11.652, 11.653),              # outside_day (next midnight)
    ]
    clean, log = clean_quotes(pd.DataFrame(rows), DAY)

    assert log.removed == {"outside_day": 2, "missing": 1, "non_positive": 1,
                           "crossed_or_locked": 2, "too_wide": 1, "duplicate": 1}
    assert len(clean) == 2
    # Bookkeeping invariant: nothing disappears without being counted.
    assert log.rows_in == log.rows_out + sum(log.removed.values())
    assert log.rows_out == len(clean)


def test_clean_quotes_sorts_and_counts_out_of_order():
    rows = [quote(START + 3 * S, 11.652, 11.653),
            quote(START + 1 * S, 11.651, 11.653),
            quote(START + 2 * S, 11.650, 11.653)]
    clean, log = clean_quotes(pd.DataFrame(rows), DAY)
    assert clean["timestamp"].is_monotonic_increasing
    assert log.info["out_of_order"] == 1  # only row 2 is smaller than its predecessor


def test_clean_quotes_keeps_repeated_book_state_at_new_time():
    # The same prices at a later time are a real (unchanged) update, not a duplicate.
    rows = [quote(START + 1 * S, 11.652, 11.653), quote(START + 2 * S, 11.652, 11.653)]
    clean, log = clean_quotes(pd.DataFrame(rows), DAY)
    assert len(clean) == 2 and log.removed["duplicate"] == 0


def test_add_quote_columns():
    clean, _ = clean_quotes(pd.DataFrame([quote(START + S, 11.652, 11.655)]), DAY)
    out = add_quote_columns(clean, tick=0.001)
    assert out.loc[0, "spread_ticks"] == 3
    assert out.loc[0, "mid"] == pytest.approx(11.6535)


# ----------------------------------------------------------------------- trades

def test_clean_trades_rules_and_sign():
    rows = [
        trade(START + 1 * S, 1, "buy"),
        trade(START + 2 * S, 2, "sell", price=11.652),
        trade(START + 2 * S, 2, "sell", price=11.652),   # duplicate_id
        trade(START + 3 * S, 3, "unknown"),              # bad_side
        trade(START + 4 * S, 4, "buy", amount=-1.0),     # non_positive
        trade(START - S, 0, "buy"),                      # outside_day
    ]
    clean, log = clean_trades(pd.DataFrame(rows), DAY, tick=0.001)
    assert log.removed == {"outside_day": 1, "missing": 0, "non_positive": 1,
                           "bad_side": 1, "duplicate_id": 1}
    assert clean["id"].tolist() == [1, 2]
    assert clean["sign"].tolist() == [1, -1]
    assert clean["price_ticks"].tolist() == [11653, 11652]


# ------------------------------------------------------------------------- gaps

def test_find_gaps():
    ts = pd.Series([0, 1 * S, 2 * S, 12 * S, 13 * S])
    gaps = find_gaps(ts, min_gap_seconds=5)
    assert len(gaps) == 1
    assert gaps.loc[0, "seconds"] == 10
    assert gaps.loc[0, "start_us"] == 2 * S
