"""When would our resting order have been filled? Queue-position model for top-of-book data.

Our order was never really in the market, so fills must be inferred. Exchanges fill
orders at one price in order of arrival, so we track `ahead`: the size queued before us.

Joining      At the best price: everything displayed there is ahead of us.
             Better than the best price: nobody is ahead (ahead = 0).
             Behind the best price: that queue is not in our data. We assume everybody is
             ahead of us once the level becomes the best one (pessimistic).

Trades       A trade against our side at our price reduces `ahead`. We are filled when the
             volume traded after the queue is used up covers our order.
             A trade at a WORSE price than ours fills us: it must have passed our level.

Quotes       The opposite best price reaches ours: filled.
             Our side's best price falls below ours: the queue ahead is gone (ahead = 0).
             The displayed size drops without a trade: somebody cancelled, but was that
             order ahead of or behind us? Unknown, so there are variants:
               "pessimistic"  all cancellations are behind us
               "proportional" cancellations are spread evenly over the queue
             In both, `ahead` can never exceed the displayed size.
               "front"        nobody is ever ahead of us: unrealistic, an optimistic case

Not modelled: our order does not change what others do, and is filled completely or not at all.
"""

from __future__ import annotations

QUEUE_MODELS = ("pessimistic", "proportional", "front")


class RestingOrder:
    """sign = +1: our bid, -1: our ask. Prices in ticks, sizes in asset units.

    Comparisons use sign * price, so "higher is more aggressive" holds for both sides.
    """

    def __init__(self, sign: int, price: int, size: float, queue_model: str = "pessimistic"):
        if queue_model not in QUEUE_MODELS:
            raise ValueError(f"queue_model must be one of {QUEUE_MODELS}")
        self.sign, self.price, self.size = sign, price, size
        self.proportional = queue_model == "proportional"
        self.front = queue_model == "front"
        self.ahead: float | None = None     # None = level not visible yet
        self._shown: float | None = None    # displayed size at the last quote on our level
        self._traded = 0.0                  # volume traded on our level since then

    def on_quote(self, own_best: int, own_size: float, opposite_best: int) -> bool:
        """New book state. own_best is the best price on OUR side. Returns True if filled."""
        s = self.sign
        if s * opposite_best <= s * self.price:
            return True
        if own_best == self.price:
            if self.ahead is None:
                self.ahead = 0.0 if self.front else own_size
            elif self.proportional and self._shown is not None:
                left = self._shown - self._traded
                cancelled = left - own_size
                if cancelled > 0 and self.ahead > 0:
                    self.ahead *= 1 - cancelled / left
            self.ahead = min(self.ahead, own_size)
            self._shown = own_size
        else:
            if s * own_best < s * self.price:
                self.ahead = 0.0
            self._shown = None
        self._traded = 0.0
        return False

    def on_trade(self, price: int, amount: float, aggressor_sign: int) -> bool:
        """A trade happened. Returns True if it fills our order completely."""
        s = self.sign
        if aggressor_sign == s:             # buyers hit asks, sellers hit bids
            return False
        if s * price < s * self.price:
            return True
        if price == self.price and self.ahead is not None:
            self.ahead -= amount
            self._traded += amount
            return self.ahead + self.size <= 0
        return False
