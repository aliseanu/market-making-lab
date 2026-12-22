import numpy as np
import pandas as pd
import pytest

from mmlab.backtest.calibration import fill_probability, fit_fill_rate, price_on_grid, probe_orders, volatility
from mmlab.markets.informed_flow import InformedFlowMarket
from mmlab.types import Quote

US = 1_000_000


def simulated_orders(share, n=60_000):
    """Orders from the REAL simulator class, so the test also proves that both formulas agree."""
    market = InformedFlowMarket(sigma=1.4, arrival_rate=0.8, decay=0.7, informed_share=share, informed_horizon=1.0)
    market.reset(1, n)
    rng = np.random.default_rng(2)
    rows = []
    for i in range(n):
        s = float(market.price_path[i])
        bid = int(np.floor(s - rng.uniform(0, 3)))
        rows.append((s - bid, bool(market.price_path[i + 1] < bid), len(market.step(Quote(bid, None))) > 0))
    return pd.DataFrame(rows, columns=["d", "informed", "filled"])


def test_known_parameters_are_recovered():
    fit = fit_fill_rate(simulated_orders(0.6), with_informed=True)
    assert fit.arrival_rate == pytest.approx(0.8, rel=0.06)
    assert fit.decay == pytest.approx(0.7, rel=0.06)
    assert fit.informed_share == pytest.approx(0.6, abs=0.03)


def test_no_informed_flow_is_recognised():
    assert fit_fill_rate(simulated_orders(0.0), with_informed=True).informed_share < 0.02


def test_fill_probability_by_hand():
    assert fill_probability(0.0, False, 0.5, 1.0, 0.0) == pytest.approx(1 - np.exp(-0.5))
    assert fill_probability(9.9, True, 2.0, 1.0, 1.0) == pytest.approx(1 - np.exp(-2.0))


def test_volatility_of_a_random_walk():
    mid = np.cumsum(np.random.default_rng(0).choice([-2, 2], 50_000))
    q = pd.DataFrame({"timestamp": np.arange(50_000) * US, "bid_ticks": mid, "ask_ticks": mid + 1})
    assert volatility(q) == pytest.approx(2.0, rel=0.02)


def test_probe_orders_assigns_fill_to_the_right_second():
    rows = [(s + 0.5, 100, 101, 50, 50) for s in range(6)]
    q = pd.DataFrame(rows, columns=["timestamp", "bid_ticks", "ask_ticks", "bid_amount", "ask_amount"])
    q["timestamp"] = (q["timestamp"] * US).astype("int64")
    # decisions at 1, 2, 3, ...; a trade through the bid at 3.02 s still hits the order of decision 2 (latency 50 ms)
    t = pd.DataFrame({"timestamp": [int(3.02 * US)], "price_ticks": [98], "sign": [-1], "amount": [1.0]})
    o = probe_orders(q, t, 0, half_spread=0.5, lot_size=10)[1]
    buys = o.iloc[:len(o) // 2]
    assert buys["filled"].tolist() == [False, True] + [False] * (len(buys) - 2)
    assert buys["d"].iloc[0] == pytest.approx(0.5)      # fair value 100.5, bid 100


def test_price_on_grid_uses_the_last_known_quote():
    q = pd.DataFrame({"timestamp": [0, int(0.9 * US), int(1.1 * US), 2 * US + 1], "bid_ticks": [100, 101, 105, 105],
                      "ask_ticks": [101, 102, 106, 106], "bid_amount": [1.0, 3, 1, 1], "ask_amount": [1.0, 1, 1, 1]})
    np.testing.assert_allclose(price_on_grid(q), [100.5, 101.75, 105.5])
