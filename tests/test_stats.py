import numpy as np
import pandas as pd
import pytest

from mmlab.data.stats import counts_per_minute, quote_durations_us, time_weighted_spread_share


def test_quote_durations_last_quote_lasts_until_end():
    assert quote_durations_us(pd.Series([0, 10, 40]), end_us=100).tolist() == [10, 30, 60]


def test_time_weighted_spread_share_hand_example():
    # 1 tick for 10 us, 2 ticks for 30 us, 7 ticks (-> "5+") for 60 us. Total 100 us.
    quotes = pd.DataFrame({"timestamp": [0, 10, 40], "spread_ticks": [1, 2, 7]})
    share = time_weighted_spread_share(quotes, end_us=100)
    assert share["1"] == pytest.approx(0.10)
    assert share["2"] == pytest.approx(0.30)
    assert share["5+"] == pytest.approx(0.60)
    assert share.sum() == pytest.approx(1.0)


def test_time_weighting_differs_from_counting():
    # Many 2-tick updates in a short burst, one long 1-tick period.
    quotes = pd.DataFrame({"timestamp": [0, 1, 2, 3, 4], "spread_ticks": [2, 2, 2, 2, 1]})
    share = time_weighted_spread_share(quotes, end_us=100)
    assert share["1"] == pytest.approx(0.96)  # by count it would only be 20 %


def test_counts_per_minute():
    minute = 60_000_000
    counts = counts_per_minute(pd.Series([0, 1, minute + 5, 1439 * minute]), start_us=0)
    assert counts.shape == (1440,)
    assert counts[0] == 2 and counts[1] == 1 and counts[1439] == 1
    assert counts.sum() == 4
