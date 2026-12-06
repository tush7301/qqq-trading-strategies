"""Strategy slot 3 - Mean reversion (technical indicators). Owner: Aisha Ahmad

Idea: short-term overreactions in a broad index tend to partially revert.
Buy when QQQ is oversold, exit when it normalizes.

Suggested path
  - RSI(2..14) entry below `entry` (e.g. 10-30), exit above `exit` (e.g. 50-70);
    or Bollinger %B < 0 entry, > 0.5 exit.
  - Optional trend filter: only go long if AdjClose > SMA(200).
  - Entry/exit with memory = a small state machine: loop over days, or
    build an entry/exit signal Series and forward-fill (pd.Series.ffill).
  - Watch turnover: compare Sharpe at 0 vs 10 bps.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from qqq.strategies.base import Strategy


class MeanReversion(Strategy):
    name = "mean_reversion"

    def __init__(self, rsi_window: int = 2, entry: float = 10.0, exit: float = 70.0,
                 trend_filter: int | None = 200):
        self.rsi_window = rsi_window
        self.entry = entry
        self.exit = exit
        self.trend_filter = trend_filter

    @staticmethod
    def _rsi(close: pd.Series, window: int) -> pd.Series:
        """Wilder's RSI (exponential smoothing with alpha = 1/window)."""
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
        avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
        rs = avg_gain / avg_loss
        rsi = 100.0 - 100.0 / (1.0 + rs)
        # avg_loss == 0 with gains -> rs = inf -> RSI = 100 (handled by the formula);
        # flat series gives 0/0 = NaN, treat as neutral.
        return rsi.fillna(50.0).where(avg_gain.notna(), np.nan)

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["AdjClose"]
        rsi = self._rsi(close, self.rsi_window)

        if self.trend_filter:
            sma = close.rolling(self.trend_filter).mean()
            allowed = (close > sma).to_numpy()  # False while SMA is warming up
        else:
            allowed = np.ones(len(close), dtype=bool)

        rsi_v = rsi.to_numpy()
        pos = np.zeros(len(close), dtype=float)
        in_trade = False
        for i in range(len(close)):
            r = rsi_v[i]
            if np.isnan(r):
                pos[i] = 0.0
                in_trade = False
                continue
            if in_trade:
                if r > self.exit:
                    in_trade = False
            elif r < self.entry and allowed[i]:
                in_trade = True
            pos[i] = 1.0 if in_trade else 0.0

        return pd.Series(pos, index=prices.index, name=self.name)


    def params(self) -> dict:
        return {"rsi_window": self.rsi_window, "entry": self.entry, "exit": self.exit,
                "trend_filter": self.trend_filter}
