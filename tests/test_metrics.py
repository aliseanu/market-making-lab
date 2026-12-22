import numpy as np
import pytest

from mmlab.analysis.metrics import max_drawdown, sharpe_ratio, standard_error


def test_standard_error_by_hand():
    # mean 4, squared deviations 4 + 0 + 4 = 8, variance 8 / 2 = 4, sd 2
    assert standard_error([2, 4, 6]) == pytest.approx(2 / np.sqrt(3))


def test_max_drawdown():
    assert max_drawdown([0, 5, 3, 8, 1, 6]) == 7          # from 8 down to 1
    assert max_drawdown([0, 1, 2, 3]) == 0                # never falls
    assert max_drawdown([0, -4]) == 4                     # loss right from the start


def test_sharpe_by_hand():
    # equity every 2nd step: 0, 1, 4, 6 -> PnL 1, 3, 2: mean 2, sd 1, three intervals
    assert sharpe_ratio([0, 9, 1, 9, 4, 9, 6], steps_per_interval=2) == pytest.approx(2 * np.sqrt(3))


def test_sharpe_does_not_depend_on_position_size():
    equity = np.cumsum(np.random.default_rng(0).normal(0.1, 1, 601))
    assert sharpe_ratio(10 * equity, 60) == pytest.approx(sharpe_ratio(equity, 60))
