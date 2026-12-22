import math

import numpy as np
import pytest

from mmlab.engine.simulator import make_post_only, run_simulation
from mmlab.fairvalue.models import MicropriceModel, MidModel, fair_value
from mmlab.fairvalue.regression import ols
from mmlab.markets.random_flow import RandomFlowMarket
from mmlab.strategies.avellaneda_stoikov import AvellanedaStoikovStrategy
from mmlab.strategies.naive import NaiveStrategy
from mmlab.types import MarketState, Quote

NAIVE = NaiveStrategy(half_spread=1.3, max_inventory=20)
AS = AvellanedaStoikovStrategy(gamma=0.01, sigma=1.0, k=1.0, tau=60.0, max_inventory=20)


def run(strategy=NAIVE, seed=1, n_steps=2_000, fv=None, fee=0.0):
    return run_simulation(RandomFlowMarket(), strategy, fv or MicropriceModel(), n_steps, seed, fee)


# -------------------------------------------------------------- market A

def test_microprice_equals_hidden_price():
    market = RandomFlowMarket(start_price=100.3)
    market.reset(seed=0, n_steps=1)
    s = market.state()
    assert (s.best_bid, s.best_ask) == (100, 101)
    assert fair_value(MicropriceModel(), s.best_bid, s.best_ask, s.bid_size, s.ask_size, 1) == pytest.approx(100.3)


def test_fill_rate_matches_formula():
    n = 100_000
    market = RandomFlowMarket(sigma=0.0, start_price=100.5, arrival_rate=0.5, decay=1.0)
    market.reset(seed=3, n_steps=n)
    fills = [f for _ in range(n) for f in market.step(Quote(bid=100, ask=102))]
    for side, distance in [("buy", 0.5), ("sell", 1.5)]:
        p = 1 - math.exp(-0.5 * math.exp(-distance))
        observed = sum(f.side == side for f in fills) / n
        assert abs(observed - p) < 4 * math.sqrt(p * (1 - p) / n)    # within 4 standard errors


def test_no_adverse_selection_in_market_a():
    """After a fill, the hidden price must not move against us on average."""
    n = 100_000
    market = RandomFlowMarket()
    market.reset(seed=4, n_steps=n)
    moves = []
    for i in range(n):
        s = market.state()
        for f in market.step(Quote(bid=s.best_bid, ask=s.best_ask)):
            moves.append(f.sign * (market.price_path[i + 1] - market.price_path[i]))
    moves = np.array(moves)
    assert abs(moves.mean()) < 4 * moves.std() / math.sqrt(moves.size)


def test_day2_regression_on_simulated_book_gives_beta_one():
    """Same regression as on the real data. LINKUSDT at 1 s gave beta = 1.02."""
    n = 50_000
    market = RandomFlowMarket()
    market.reset(seed=5, n_steps=n)
    mid, x = np.empty(n), np.empty(n)
    for i in range(n):
        s = market.state()
        mid[i] = s.mid
        x[i] = s.bid_size / (s.bid_size + s.ask_size) - 0.5
        market.step(Quote(None, None))
    r = ols(x[:-1], np.diff(mid))
    assert abs(r.beta - 1.0) < 4 * r.se_beta


# -------------------------------------------------------------- simulator

@pytest.mark.parametrize("strategy", [NAIVE, AS])
def test_accounting_is_consistent(strategy):
    r = run(strategy, fee=0.1)
    assert r.pnl == pytest.approx(r.spread_pnl + r.inventory_pnl - r.fees, abs=1e-6)
    assert r.inventory[-1] == sum(f.sign * f.size for f in r.fills)
    assert np.abs(r.inventory).max() <= 20
    # Recompute the final PnL from the list of fills only, without the ledger.
    cash = -sum(f.sign * f.price * f.size + 0.1 * f.size for f in r.fills)
    assert r.pnl == pytest.approx(cash + r.inventory[-1] * r.mid[-1], abs=1e-6)


def test_same_seed_same_run_other_seed_other_run():
    a, b, c = run(seed=1), run(seed=1), run(seed=2)
    np.testing.assert_array_equal(a.equity, b.equity)
    assert a.fills == b.fills
    assert not np.array_equal(a.mid, c.mid)


def test_common_random_numbers_same_path_for_different_strategies():
    a, b = run(NAIVE), run(AS)
    np.testing.assert_array_equal(a.mid, b.mid)
    assert a.fills != b.fills


def test_strategy_sees_only_the_past():
    """Rewrite all prices after step 500: everything before must stay identical."""
    class Shocked(RandomFlowMarket):
        def reset(self, seed, n_steps):
            super().reset(seed, n_steps)
            self.price_path[501:] += 300      # rewrite the future

    a = run(AS, n_steps=1_000)
    b = run_simulation(Shocked(), AS, MicropriceModel(), 1_000, seed=1)
    np.testing.assert_array_equal(a.inventory[:502], b.inventory[:502])
    np.testing.assert_array_equal(a.equity[:501], b.equity[:501])
    assert not np.array_equal(a.mid[501:], b.mid[501:])


def test_post_only():
    state = MarketState(0, 100, 101, 1, 1)
    assert make_post_only(Quote(bid=105, ask=90), state) == Quote(bid=100, ask=101)
    assert make_post_only(Quote(bid=None, ask=103), state) == Quote(bid=None, ask=103)


def test_fair_value_models_are_interchangeable():
    assert run(fv=MidModel()).fills != run(fv=MicropriceModel()).fills
