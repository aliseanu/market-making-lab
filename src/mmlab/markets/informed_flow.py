"""Market B: like market A, but some traders know where the price is going.

A fraction `informed_share` (alpha) of the arriving orders comes from informed
traders who know the hidden price S at time t + informed_horizon. They do not care
about the distance to today's price, only about their profit:

    they buy  at our ask  only if  S(t + horizon) > ask,
    they sell at our bid  only if  S(t + horizon) < bid.

Fill rate of our ask:
    A * [ (1 - alpha) * exp(-k * distance)  +  alpha * 1{S(t + horizon) > ask} ]

So informed traders fill us exactly when we are about to lose: adverse selection.
With alpha = 0 this is market A, fill for fill (tested).

Only the MARKET knows the future price. It never appears in MarketState, so
strategies cannot use it.
"""

from __future__ import annotations

from mmlab.markets.random_flow import RandomFlowMarket


class InformedFlowMarket(RandomFlowMarket):
    name = "informed flow"

    def __init__(self, informed_share: float = 0.3, informed_horizon: float = 5.0, **market_a_params):
        super().__init__(**market_a_params)
        if not 0 <= informed_share <= 1:
            raise ValueError("informed_share must be between 0 and 1")
        self.informed_share = informed_share
        # The informed traders need prices beyond the last step of the run.
        self.extra_steps = round(informed_horizon / self.dt)

    def fill_rate(self, side: str, price: float) -> float:
        future = float(self.price_path[self._i + self.extra_steps])
        profitable = future < price if side == "buy" else future > price
        uninformed = (1 - self.informed_share) * super().fill_rate(side, price)
        informed = self.informed_share * self.arrival_rate * profitable
        return uninformed + informed
