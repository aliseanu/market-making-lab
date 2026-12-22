"""PnL accounting: cash, inventory and where the profit came from.

Total equity (mark-to-market):   equity = cash + inventory * mid

The same number, split by source:
    spread_pnl     sum over fills of  sign * (mid at fill - fill price) * size
    inventory_pnl  sum over time of   inventory * (change of mid)
    fees           sum of fees paid (negative = rebate received)
    equity = spread_pnl + inventory_pnl - fees       (exact identity, tested)
"""

from __future__ import annotations

from mmlab.types import Fill


class Ledger:
    def __init__(self, initial_mid: float, fee_per_unit: float = 0.0):
        self.fee_per_unit = fee_per_unit
        self.mid = initial_mid
        self.cash = 0.0
        self.inventory = 0.0
        self.spread_pnl = 0.0
        self.inventory_pnl = 0.0
        self.fees = 0.0

    def apply_fill(self, fill: Fill) -> None:
        """Book a fill that happens while the mid is `self.mid`."""
        fee = self.fee_per_unit * fill.size
        self.cash -= fill.sign * fill.price * fill.size + fee
        self.inventory += fill.sign * fill.size
        self.spread_pnl += fill.sign * (self.mid - fill.price) * fill.size
        self.fees += fee

    def mark(self, new_mid: float) -> None:
        """Move the mid; the inventory held during the move gains or loses."""
        self.inventory_pnl += self.inventory * (new_mid - self.mid)
        self.mid = new_mid

    @property
    def equity(self) -> float:
        return self.cash + self.inventory * self.mid
