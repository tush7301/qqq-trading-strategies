"""Strategy slot 4 - Time-series momentum / volatility targeting.
Owner: PrathameshPatwardhan

Idea: positive past returns predict positive future returns (trend persistence),
and scaling exposure inversely to recent volatility improves risk-adjusted returns
(volatility clusters; crashes happen in high-vol regimes).

Signal at the close of day t (AdjClose only, trailing windows only):

    mom_t = AdjClose_{t-skip} / AdjClose_{t-lookback} - 1

    mom_t > 0  ->  long  (1)
    mom_t < 0  ->  short (-1) if allow_short, else flat (0)
    mom_t = 0  ->  flat  (0)

    Before the lookback window is full -> 0 (warm-up).

Sizing (volatility targeting, Moreira & Muir 2017):

    position_t = signal_t * min(1, target_vol / realized_vol_t)
    realized_vol = annualized std of the last `vol_window` daily returns
    (known at close t). Exposure is cut in turbulent markets, where crashes
    cluster; it is never levered above the signal. target_vol=None means no
    scaling (momentum-only).

`mode` selects which of the three variants in the slot brief to run:
    "momentum"   - signal only, no vol scaling
    "vol_target" - always long, scaled by volatility (signal ignored)
    "combined"   - signal scaled by volatility (default)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from qqq import features as F
from qqq.strategies.base import Strategy

MODES = ("momentum", "vol_target", "combined")


class MomentumVolTarget(Strategy):
    name = "momentum_vol_target"

    def __init__(self, lookback: int = 126, skip: int = 0, target_vol: float | None = 0.15,
                 vol_window: int = 20, allow_short: bool = False,
                 mode: str = "combined"):
        if not (isinstance(lookback, (int, np.integer)) and lookback >= 2):
            raise ValueError("lookback must be an integer >= 2")
        if not (isinstance(skip, (int, np.integer)) and 0 <= skip < lookback):
            raise ValueError("skip must be an integer in [0, lookback)")
        if not (target_vol is None
                or (isinstance(target_vol, (int, float)) and target_vol > 0)):
            raise ValueError("target_vol must be None or a positive number")
        if not (isinstance(vol_window, (int, np.integer)) and vol_window >= 2):
            raise ValueError("vol_window must be an integer >= 2")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.lookback = int(lookback)
        self.skip = int(skip)
        self.target_vol = None if target_vol is None else float(target_vol)
        self.vol_window = int(vol_window)
        self.allow_short = bool(allow_short)
        self.mode = mode

    def _signal(self, prices: pd.DataFrame) -> pd.Series:
        mom = F.momentum(prices, self.lookback, self.skip)
        low = -1.0 if self.allow_short else 0.0
        sig = np.where(mom > 0, 1.0, np.where(mom < 0, low, 0.0))
        return pd.Series(sig, index=prices.index)

    def _vol_scale(self, prices: pd.DataFrame) -> pd.Series:
        vol = F.rolling_volatility(prices, self.vol_window)  # annualized, trailing
        return (self.target_vol / vol).clip(upper=1.0).fillna(1.0)

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        if self.mode == "vol_target":
            pos = pd.Series(1.0, index=prices.index)
        else:
            pos = self._signal(prices)
        if self.mode != "momentum" and self.target_vol is not None:
            pos = pos * self._vol_scale(prices)
        return pos.rename("position")

    def params(self) -> dict:
        return {"lookback": self.lookback, "skip": self.skip, "target_vol": self.target_vol,
                "vol_window": self.vol_window, "allow_short": self.allow_short,
                "mode": self.mode}