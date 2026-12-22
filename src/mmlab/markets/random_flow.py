"""Market A: purely random order flow, no informed traders.

Price.  A hidden efficient price S follows a Gaussian random walk:
        S(t + dt) = S(t) + sigma * sqrt(dt) * Z,   Z ~ N(0, 1).

Book.   The visible book is the pair of whole ticks around S, so the spread is
        always 1 tick (as in the real data). The queue sizes reveal where S lies
        between them: imbalance = S - best_bid. Hence microprice = S, i.e. the
        microprice is the correct fair value BY CONSTRUCTION. In the real data
        that holds for LINKUSDT at 1 s (beta = 1.02) but not at longer horizons.

Fills.  Incoming market orders reach a quote at distance d from S at Poisson
        rate A * exp(-k * d), independently for each side. The probability of at
        least one in a step is 1 - exp(-A * exp(-k * d) * dt). At most one fill
        per side and step; keep A * dt small so that this loses little.

        Fills do not depend on the NEXT price move: no adverse selection.

Randomness. Prices and fills use separate random streams, drawn in full at
        reset. Two strategies with the same seed therefore see exactly the same
        price path and the same fill "lottery numbers", whatever they quote.
"""

from __future__ import annotations

import math

import numpy as np

from mmlab.types import Fill, MarketState, Quote


class RandomFlowMarket:
    name = "random flow"
    extra_steps = 0  # price steps simulated beyond the end of the run (see InformedFlowMarket)

    def __init__(self, sigma: float = 1.0, arrival_rate: float = 0.5, decay: float = 1.0,
                 dt: float = 1.0, start_price: float = 10_000.5, depth: float = 1_000.0):
        self.sigma = sigma                  # ticks per sqrt(second)
        self.arrival_rate = arrival_rate    # A, market orders per second and side at distance 0
        self.decay = decay                  # k, 1 / tick
        self.dt = dt                        # seconds per step
        self.start_price = start_price      # ticks
        self.depth = depth                  # total size shown at best bid + best ask

    def reset(self, seed: int, n_steps: int) -> None:
        price_seed, fill_seed = np.random.SeedSequence(seed).spawn(2)
        n_moves = n_steps + self.extra_steps
        moves = np.random.default_rng(price_seed).normal(0.0, self.sigma * math.sqrt(self.dt), n_moves)
        self.price_path = self.start_price + np.concatenate([[0.0], np.cumsum(moves)])
        self._uniforms = np.random.default_rng(fill_seed).random((n_steps, 2)).tolist()
        self._i = 0

    def state(self) -> MarketState:
        s = float(self.price_path[self._i])
        best_bid = math.floor(s)
        imbalance = min(max(s - best_bid, 0.01), 0.99)  # never show an empty queue
        return MarketState(t=self._i * self.dt, best_bid=best_bid, best_ask=best_bid + 1,
                           bid_size=self.depth * imbalance, ask_size=self.depth * (1 - imbalance))

    def fill_rate(self, side: str, price: float) -> float:
        """Expected fills per second for our order at `price` ("buy" = our bid)."""
        s = float(self.price_path[self._i])
        distance = s - price if side == "buy" else price - s
        return self.arrival_rate * math.exp(-self.decay * distance)

    def step(self, quote: Quote) -> list[Fill]:
        t = self._i * self.dt
        fills = []
        u_buy, u_sell = self._uniforms[self._i]
        for side, price, u in (("buy", quote.bid, u_buy), ("sell", quote.ask, u_sell)):
            # P(at least one arrival in dt) for a Poisson process
            if price is not None and u < 1.0 - math.exp(-self.fill_rate(side, price) * self.dt):
                fills.append(Fill(t, side, price, quote.size))
        self._i += 1
        return fills
