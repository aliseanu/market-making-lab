import datetime as dt

import numpy as np
import pandas as pd
import pytest

from mmlab.data.cleaning import day_bounds_us
from mmlab.data.features import asof_index, build_features, imbalance, microprice

DAY = dt.date(2026, 11, 1)
START, END = day_bounds_us(DAY)
S = 1_000_000


def book(rows):
    """rows: (time offset in seconds, bid_ticks, ask_ticks, bid_amount, ask_amount)"""
    return pd.DataFrame([{"timestamp": START + int(t * S), "bid_ticks": b, "ask_ticks": a,
                          "bid_amount": qb, "ask_amount": qa} for t, b, a, qb, qa in rows])


QUOTES = book([
    (0.5, 100, 101, 3.0, 1.0),   # I = 0.75, x = +0.25
    (2.0, 101, 102, 1.0, 1.0),   # I = 0.50, x = 0
    (3.5, 99, 101, 1.0, 3.0),    # I = 0.25, spread 2 -> x = -0.5
])


def test_asof_index_includes_quote_at_exact_time():
    ts = np.array([10, 20, 30])
    assert asof_index(ts, np.array([5, 10, 19, 20, 35])).tolist() == [-1, 0, 0, 1, 2]


def test_microprice_properties():
    assert microprice(100, 101, 1, 1) == pytest.approx(100.5)   # balanced -> mid
    assert microprice(100, 101, 5, 0) == pytest.approx(101.0)   # no ask queue -> ask
    assert microprice(100, 101, 3, 1) == pytest.approx(100.75)
    assert imbalance(3, 1) == pytest.approx(0.75)


def test_features_hand_example():
    f = build_features(QUOTES, DAY, step_s=1, horizons_s=(1,)).set_index("t_us")
    # grid point 00:00:00 has no quote yet -> dropped
    assert f.index[0] == START + 1 * S
    assert f.loc[START + 1 * S, "x"] == pytest.approx(0.25)
    assert f.loc[START + 2 * S, "x"] == pytest.approx(0.0)        # quote at exactly 2.0 s is known
    assert f.loc[START + 4 * S, "x"] == pytest.approx(-0.5)
    assert f.loc[START + 4 * S, "spread_ticks"] == 2
    # y_1s = mid(t+1) - mid(t)
    assert f.loc[START + 1 * S, "y_1s"] == pytest.approx(101.5 - 100.5)
    assert f.loc[START + 2 * S, "y_1s"] == pytest.approx(0.0)
    assert f.loc[START + 3 * S, "y_1s"] == pytest.approx(100.0 - 101.5)


def test_features_use_only_past_quotes():
    f = build_features(QUOTES, DAY, step_s=1, horizons_s=(1,))
    assert (f["quote_ts_us"] <= f["t_us"]).all()


def test_labels_do_not_cross_midnight():
    f = build_features(QUOTES, DAY, step_s=1, horizons_s=(1, 10))
    last = f["t_us"] == END - 1 * S
    assert f.loc[last, "y_1s"].isna().all()
    assert f.loc[f["t_us"] == END - 2 * S, "y_1s"].notna().all()
    assert f.loc[f["t_us"] >= END - 10 * S, "y_10s"].isna().all()
    assert f.loc[f["t_us"] == END - 11 * S, "y_10s"].notna().all()


def test_no_look_ahead_changing_the_future_does_not_change_features():
    """Core look-ahead test: rewrite every quote after a cut-off time.

    All feature columns at or before the cut-off must stay identical. Only labels
    (which by definition look forward) may change.
    """
    rng = np.random.default_rng(0)
    n = 500
    times = np.sort(rng.uniform(0, 600, n))
    bids = 1000 + np.cumsum(rng.choice([-1, 0, 1], n))
    quotes = book([(t, b, b + 1, rng.uniform(1, 5), rng.uniform(1, 5)) for t, b in zip(times, bids)])

    cut = START + 300 * S
    future = quotes["timestamp"] > cut
    changed = quotes.copy()
    changed.loc[future, "bid_ticks"] += 50
    changed.loc[future, "ask_ticks"] += 50
    changed.loc[future, "bid_amount"] *= 7

    a = build_features(quotes, DAY, horizons_s=(5,))
    b = build_features(changed, DAY, horizons_s=(5,))
    feature_cols = ["t_us", "quote_ts_us", "mid_ticks", "spread_ticks", "imbalance", "x"]
    past_a = a.loc[a["t_us"] <= cut, feature_cols]
    past_b = b.loc[b["t_us"] <= cut, feature_cols]
    pd.testing.assert_frame_equal(past_a, past_b)
    # Sanity check that the test can fail: the future part did change.
    assert not a.loc[a["t_us"] > cut, "mid_ticks"].equals(b.loc[b["t_us"] > cut, "mid_ticks"])


def test_unsorted_quotes_rejected():
    with pytest.raises(ValueError):
        build_features(QUOTES.iloc[::-1], DAY)
