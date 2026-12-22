import numpy as np
import pytest

from mmlab.engine.ledger import Ledger
from mmlab.types import Fill


def test_hand_example_three_fills():
    """Checked by hand. Fee 0.1 per unit."""
    ledger = Ledger(initial_mid=100.5, fee_per_unit=0.1)
    ledger.apply_fill(Fill(0, "buy", 100, 2))    # cash -200.2, inventory 2
    ledger.mark(101.5)
    ledger.apply_fill(Fill(1, "sell", 102, 1))   # cash -200.2 + 101.9 = -98.3, inventory 1
    ledger.mark(99.5)
    ledger.apply_fill(Fill(2, "sell", 100, 1))   # cash -98.3 + 99.9 = 1.6, inventory 0

    assert ledger.inventory == 0
    assert ledger.cash == pytest.approx(1.6)
    assert ledger.equity == pytest.approx(1.6)
    assert ledger.spread_pnl == pytest.approx(2 * 0.5 + 0.5 + 0.5)
    assert ledger.inventory_pnl == pytest.approx(2 * 1.0 + 1 * (-2.0))
    assert ledger.fees == pytest.approx(0.4)


def test_round_trip_at_same_price_costs_exactly_the_fees():
    ledger = Ledger(initial_mid=50.0, fee_per_unit=0.25)
    ledger.apply_fill(Fill(0, "buy", 49, 3))
    ledger.mark(70.0)
    ledger.apply_fill(Fill(1, "sell", 49, 3))
    assert ledger.equity == pytest.approx(-2 * 3 * 0.25)


def test_decomposition_adds_up_for_random_trading():
    rng = np.random.default_rng(0)
    ledger = Ledger(initial_mid=1000.0, fee_per_unit=0.05)
    signed = 0.0
    for i in range(2_000):
        fill = Fill(i, str(rng.choice(["buy", "sell"])), float(rng.integers(990, 1010)), float(rng.integers(1, 5)))
        ledger.apply_fill(fill)
        signed += fill.sign * fill.size
        ledger.mark(ledger.mid + rng.normal())
    assert ledger.inventory == signed
    assert ledger.equity == pytest.approx(ledger.spread_pnl + ledger.inventory_pnl - ledger.fees, abs=1e-6)
