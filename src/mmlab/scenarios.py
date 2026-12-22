"""Build markets and strategies for the scenarios in configs/simulation.toml.

Coarse ticks
------------
The simulator always works in the market's own ticks. If one tick is m base
ticks wide, the same economy has to be expressed in the new unit:

    sigma -> sigma / m    (the same dollar move is fewer ticks)
    k     -> k * m        (one tick further away is m times the distance)
    gamma -> gamma * m    (gamma * PnL has no unit, and PnL is m times fewer ticks)

PnL is multiplied by m afterwards (`tick_multiple`), so all scenarios are
reported in base ticks and can be compared. The price path in base ticks is
identical for the same seed.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from mmlab.engine.simulator import RunResult, run_simulation
from mmlab.fairvalue.models import FairValueModel
from mmlab.markets.informed_flow import InformedFlowMarket
from mmlab.markets.random_flow import RandomFlowMarket
from mmlab.strategies.avellaneda_stoikov import AvellanedaStoikovStrategy
from mmlab.strategies.base import Strategy
from mmlab.strategies.naive import NaiveStrategy

START_PRICE = 10_000.5  # base ticks


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    market: RandomFlowMarket
    strategies: tuple[Strategy, ...]
    n_steps: int
    fee_per_unit: float      # in the market's own ticks
    tick_multiple: float     # multiply PnL and markouts by this to get base ticks

    def run(self, strategy: Strategy, fv_model: FairValueModel, seed: int) -> RunResult:
        return run_simulation(self.market, strategy, fv_model, self.n_steps, seed, self.fee_per_unit)


def build_scenario(cfg: dict, key: str) -> Scenario:
    overrides = dict(cfg["scenarios"][key])
    label = overrides.pop("label")
    m = float(overrides.pop("tick_multiple", 1))
    informed = {name: overrides.pop(name) for name in ("informed_share", "informed_horizon") if name in overrides}
    params = {**cfg["market"], **overrides}
    params["sigma"] /= m
    params["decay"] *= m
    params["start_price"] = START_PRICE / m
    market = InformedFlowMarket(**informed, **params) if informed else RandomFlowMarket(**params)

    s = cfg["strategy"]
    half_spread = s.get("half_spread")  # optional override in base ticks, used by both strategies
    if half_spread is not None:
        half_spread /= m
    limits = dict(size=s["size"], max_inventory=s["max_inventory"])
    avellaneda = AvellanedaStoikovStrategy(gamma=s["gamma"] * m, sigma=params["sigma"], k=params["decay"],
                                           tau=s["tau"], half_spread=half_spread, **limits)
    naive = NaiveStrategy(half_spread=avellaneda.half_spread, **limits)
    return Scenario(key, label, market, (naive, avellaneda), cfg["run"]["n_steps"],
                    cfg["run"]["fee_per_unit"] / m, m)


def load_simulation_config(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)
