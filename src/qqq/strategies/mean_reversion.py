"""Strategy slot 3 - Mean reversion (technical indicators). Owner: Aisha Ahmad

Idea: short-term overreactions in a broad index tend to partially revert.
Buy when QQQ is oversold, exit when it normalizes.

Rules (all decisions use information up to the close of day t; the backtest
engine is responsible for applying the position to day t+1 returns, exactly as
for the other slots):

  - Wilder RSI(`rsi_window`). Enter long when RSI < `entry`; exit when RSI > `exit`.
  - `trend_filter`: only *enter* when AdjClose > SMA(trend_filter). Does not force an
    exit once in a trade. None disables the filter.
  - `max_hold`: time stop. Force an exit after holding for this many days (max_hold=N
    earns at most N daily returns per trade). After a time
    stop the strategy stays flat until RSI has recovered to >= `entry`, otherwise it
    would simply re-enter the same oversold episode the next day. None disables it.
  - Long/flat only (positions are 0.0 or 1.0).

Defaults = tuned configuration (notebooks/03_mean_reversion/tuning_mean_reversion.ipynb):
    RSI(3), enter below 15, exit above 60, no trend filter, no time stop.
The initial configuration was RSI(2) 10/70 with an SMA200 trend filter.
"""
from __future__ import annotations

import pandas as pd
import numpy as np

from qqq.strategies.base import Strategy


class MeanReversion(Strategy):
    name = "mean_reversion"

    def __init__(self, rsi_window: int = 3, entry: float = 15.0, exit: float = 60.0,
                 trend_filter: int | None = None, max_hold: int | None = None):
        if not 0 < entry < exit < 100:
            raise ValueError(f"need 0 < entry < exit < 100, got entry={entry}, exit={exit}")
        if not (isinstance(rsi_window, (int, np.integer)) and rsi_window >= 1):
            raise ValueError("rsi_window must be an integer >= 1")
        if trend_filter is not None and not (isinstance(trend_filter, (int, np.integer))
                                             and trend_filter >= 2):
            raise ValueError("trend_filter must be None or an integer >= 2")
        if max_hold is not None and not (isinstance(max_hold, (int, np.integer)) and max_hold >= 1):
            raise ValueError("max_hold must be None or an integer >= 1")
        self.rsi_window = rsi_window
        self.entry = entry
        self.exit = exit
        self.trend_filter = trend_filter
        self.max_hold = max_hold

    @staticmethod
    def rsi(close: pd.Series, window: int) -> pd.Series:
        """Wilder's RSI: exponential smoothing of gains/losses with alpha = 1/window.

        NaN until `window` price changes have been seen. Causal: value at t uses prices <= t.
        """
        delta = close.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
        avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            rs = avg_gain / avg_loss
            out = 100.0 - 100.0 / (1.0 + rs)       # avg_loss == 0 -> rs = inf -> 100
        out = out.where(~(avg_gain.eq(0) & avg_loss.eq(0)), 50.0)   # flat prices -> neutral
        return out.where(avg_gain.notna() & avg_loss.notna())

    def generate_positions(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["AdjClose"]
        rsi = self.rsi(close, self.rsi_window).to_numpy()

        if self.trend_filter:
            allowed = (close > close.rolling(self.trend_filter).mean()).to_numpy()  # False in warm-up
        else:
            allowed = np.ones(len(close), dtype=bool)

        pos = np.zeros(len(close), dtype=float)
        in_trade, armed, held = False, True, 0
        for i, r in enumerate(rsi):
            if np.isnan(r):                      # indicator warm-up: stay flat
                in_trade, held = False, 0
                continue
            if in_trade:
                held += 1
                if r > self.exit:
                    in_trade = False
                elif self.max_hold is not None and held > self.max_hold:   # held max_hold days
                    in_trade, armed = False, False   # time stop; re-arm after RSI >= entry
            else:
                if r >= self.entry:
                    armed = True
                if armed and r < self.entry and allowed[i]:
                    in_trade, armed, held = True, False, 1
            pos[i] = 1.0 if in_trade else 0.0

        return pd.Series(pos, index=prices.index, name=self.name)

    def params(self) -> dict:
        return {"rsi_window": self.rsi_window, "entry": self.entry, "exit": self.exit,
                "trend_filter": self.trend_filter, "max_hold": self.max_hold}