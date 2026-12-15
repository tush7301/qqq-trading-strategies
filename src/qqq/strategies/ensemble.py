"""Strategy 6 - Ensemble of the five slot strategies.

Idea: the five strategies rest on different ideas (trend following, learned
risk-adjusted sizing, short-term mean reversion, time-series momentum, and a
statistical classifier). Their mistakes happen at different times, so combining
them should give smoother returns than any single one: the same diversification
argument as holding several assets, applied to trading signals.

Design fixed BEFORE looking at any ensemble result, to avoid tuning on validation:

    method="mean" (default)  position_t = average of the members' positions_t
                             Equal weights: no weight is estimated from returns,
                             because with five members and a 3-year validation
                             window any fitted weights would mostly fit noise.
    method="vote"            position_t = 1 if at least `min_votes` members are
                             long (position > 0) at t, else 0; by default a simple
                             majority (3 of 5). Reported as a variant; not used
                             for selection.

Every member keeps its own tuned defaults and is fitted on the training period
only (inside fit()). Positions are not shifted here; the engine trades
position[t] from t to t+1, exactly as for the members. Members are long/flat,
so the ensemble position stays in [0, 1].
"""
from __future__ import annotations

import pandas as pd

from qqq.strategies.base import Strategy
from qqq.strategies.mean_reversion import MeanReversion
from qqq.strategies.ml_classifier import MLClassifierStrategy
from qqq.strategies.momentum import MomentumVolTarget
from qqq.strategies.moving_average import MovingAverageCrossover
from qqq.strategies.neural_net import NeuralNetStrategy

MEMBERS: tuple[type[Strategy], ...] = (
    MovingAverageCrossover, NeuralNetStrategy, MeanReversion,
    MomentumVolTarget, MLClassifierStrategy,
)
METHODS = ("mean", "vote")


class Ensemble(Strategy):
    name = "ensemble"

    def __init__(self, method: str = "mean", min_votes: int | None = None,
                 members: tuple[Strategy, ...] | None = None):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.members = tuple(members) if members is not None else tuple(cls() for cls in MEMBERS)
        if not self.members:
            raise ValueError("an ensemble needs at least one member")
        if min_votes is None:
            min_votes = len(self.members) // 2 + 1          # simple majority
        if not (isinstance(min_votes, int) and 1 <= min_votes <= len(self.members)):
            raise ValueError(f"min_votes must be an integer in [1, {len(self.members)}]")
        self.method = method
        self.min_votes = min_votes

    def fit(self, train_prices: pd.DataFrame) -> "Ensemble":
        for m in self.members:
            m.fit(train_prices)
        return self

    def member_positions(self, prices: pd.DataFrame) -> pd.DataFrame:
        """One column per member - handy for diagnostics in the notebook."""
        return pd.DataFrame({m.name: m.generate_positions(prices).astype(float)
                             for m in self.members}, index=prices.index)

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        pos = self.member_positions(prices)
        if self.method == "mean":
            out = pos.mean(axis=1)
        else:
            out = ((pos > 0).sum(axis=1) >= self.min_votes).astype(float)
        return out.clip(-1.0, 1.0).rename("position")

    def params(self) -> dict:
        return {"method": self.method, "min_votes": self.min_votes,
                "members": [m.name for m in self.members]}
