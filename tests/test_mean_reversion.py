"""Tests for strategy slot 3 - MeanReversion (RSI).

(The generic contract + look-ahead tests in test_contracts.py also run on it.)
"""
import numpy as np
import pandas as pd
import pytest

from qqq.data import load_prices
from qqq.evaluate import check_no_lookahead
from qqq.strategies.mean_reversion import MeanReversion


def _prices(close):
    idx = pd.bdate_range("2020-01-01", periods=len(close), name="Date")
    c = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "AdjClose": c,
                         "Volume": 1e6}, index=idx)


@pytest.fixture(scope="module")
def qqq():
    return load_prices(source="csv")


def run_with_rsi(rsi_values, monkeypatch, close=None, **kw):
    """Drive the entry/exit state machine with a hand-written RSI path."""
    n = len(rsi_values)
    p = _prices(close if close is not None else [100.0] * n)
    monkeypatch.setattr(MeanReversion, "rsi",
                        staticmethod(lambda c, w: pd.Series(rsi_values, index=c.index, dtype=float)))
    return MeanReversion(**kw).generate_positions(p).tolist()


# ------------------------------------------------------- entry / exit logic ---
def test_enters_when_oversold_and_exits_when_recovered(monkeypatch):
    #          warm-up  normal  oversold  in between (hold)  recovered
    rsi = [np.nan, 50, 12, 30, 55, 65, 40]
    assert run_with_rsi(rsi, monkeypatch, entry=15, exit=60, trend_filter=None) == \
        [0, 0, 1, 1, 1, 0, 0]


def test_thresholds_are_strict(monkeypatch):
    # RSI exactly at entry does not enter; exactly at exit does not exit
    assert run_with_rsi([50, 15, 14, 60, 61], monkeypatch, entry=15, exit=60,
                        trend_filter=None) == [0, 0, 1, 1, 0]


def test_trend_filter_gates_entries_only(monkeypatch):
    # price falls below its 3-day average on day 4, while the trade is already open
    close = [100, 101, 102, 103, 104, 90, 89, 88]
    rsi = [50, 50, 50, 50, 10, 30, 10, 70]
    pos = run_with_rsi(rsi, monkeypatch, close=close, entry=15, exit=60, trend_filter=3)
    assert pos == [0, 0, 0, 0, 1, 1, 1, 0]   # entered in an uptrend, not forced out
    # same oversold reading but price below its average from the start -> never enters
    pos2 = run_with_rsi([50, 50, 50, 10, 10, 70], monkeypatch, close=[100, 99, 98, 97, 96, 95],
                        entry=15, exit=60, trend_filter=3)
    assert pos2 == [0] * 6


def test_time_stop_and_rearm(monkeypatch):
    # stays oversold for a long time; max_hold=2 forces an exit, and no re-entry
    # until RSI has recovered to >= entry and dropped again
    rsi = [50, 10, 10, 10, 10, 20, 10, 70]
    assert run_with_rsi(rsi, monkeypatch, entry=15, exit=60, trend_filter=None, max_hold=2) == \
        [0, 1, 1, 0, 0, 0, 1, 0]


def test_max_hold_counts_days_held(monkeypatch):
    rsi = [50, 10, 10, 10, 10, 10, 10]   # stays oversold, never recovers
    for n in (1, 2, 3):
        pos = run_with_rsi(rsi, monkeypatch, entry=15, exit=60, trend_filter=None, max_hold=n)
        assert sum(pos) == n, (n, pos)    # exactly n days in the market


def test_warmup_is_flat(monkeypatch):
    assert run_with_rsi([np.nan, np.nan, 10, 70], monkeypatch, entry=15, exit=60,
                        trend_filter=None) == [0, 0, 1, 0]


# ----------------------------------------------------------------------- RSI ---
def reference_rsi(close, window):
    """Independent Wilder RSI: recursive smoothing of gains and losses, alpha = 1/window."""
    d = np.diff(close.to_numpy(), prepend=np.nan)
    out = np.full(len(d), np.nan)
    ag = al = None
    seen = 0
    for t, x in enumerate(d):
        if np.isnan(x):
            continue
        g, l_ = max(x, 0.0), max(-x, 0.0)
        a = 1.0 / window
        ag = g if ag is None else (1 - a) * ag + a * g
        al = l_ if al is None else (1 - a) * al + a * l_
        seen += 1
        if seen >= window:
            out[t] = 50.0 if ag == 0 and al == 0 else (100.0 if al == 0 else 100 - 100 / (1 + ag / al))
    return pd.Series(out, index=close.index)


@pytest.mark.parametrize("window", [2, 3, 14])
def test_rsi_matches_reference_on_qqq(window, qqq):
    got = MeanReversion.rsi(qqq["AdjClose"], window)
    exp = reference_rsi(qqq["AdjClose"], window)
    np.testing.assert_allclose(got.to_numpy(), exp.to_numpy(), rtol=0, atol=1e-9, equal_nan=True)


def test_rsi_bounds_and_edge_cases():
    up = MeanReversion.rsi(pd.Series(np.arange(1.0, 30.0)), 3)
    flat = MeanReversion.rsi(pd.Series([100.0] * 10), 3)
    assert (up.dropna() == 100).all() and (flat.dropna() == 50).all()
    r = MeanReversion.rsi(load_prices(source="csv")["AdjClose"], 3).dropna()
    assert r.between(0, 100).all()


# ------------------------------------------------------------------ real QQQ ---
def reference_positions(prices, rsi_window, entry, exit, trend_filter, max_hold):
    rsi = reference_rsi(prices["AdjClose"], rsi_window).to_numpy()
    c = prices["AdjClose"].to_numpy()
    out, in_trade, armed, held = [], False, True, 0
    for i in range(len(c)):
        ok = True
        if trend_filter:
            ok = i >= trend_filter - 1 and c[i] > c[i - trend_filter + 1:i + 1].mean()
        if np.isnan(rsi[i]):
            in_trade, held = False, 0
        elif in_trade:
            held += 1
            if rsi[i] > exit:
                in_trade = False
            elif max_hold is not None and held > max_hold:
                in_trade, armed = False, False
        else:
            if rsi[i] >= entry:
                armed = True
            if armed and rsi[i] < entry and ok:
                in_trade, armed, held = True, False, 1
        out.append(1.0 if in_trade else 0.0)
    return pd.Series(out, index=prices.index)


@pytest.mark.parametrize("kw", [
    dict(rsi_window=3, entry=15, exit=60, trend_filter=None, max_hold=None),
    dict(rsi_window=2, entry=10, exit=70, trend_filter=200, max_hold=None),
    dict(rsi_window=2, entry=5, exit=50, trend_filter=None, max_hold=5),
])
def test_matches_reference_on_qqq(kw, qqq):
    got = MeanReversion(**kw).generate_positions(qqq)
    exp = reference_positions(qqq, **kw)
    np.testing.assert_array_equal(got.to_numpy(), exp.to_numpy())


def test_long_flat_and_mostly_in_cash(qqq):
    pos = MeanReversion().generate_positions(qqq)
    assert set(pos.unique()) <= {0.0, 1.0}
    assert 0.05 < pos.loc[:"2018"].mean() < 0.30     # invested ~17% of train days


@pytest.mark.parametrize("kwargs", [dict(entry=60, exit=40), dict(entry=0), dict(exit=100),
                                    dict(rsi_window=0), dict(rsi_window=2.5),
                                    dict(trend_filter=1), dict(max_hold=0)])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        MeanReversion(**kwargs)


@pytest.mark.parametrize("strat", [MeanReversion(), MeanReversion(rsi_window=2, entry=10,
                                                                   exit=70, trend_filter=200),
                                   MeanReversion(max_hold=5)])
def test_variants_have_no_lookahead(strat, qqq):
    check_no_lookahead(strat, qqq)


def test_defaults_match_tuning():
    """Defaults = choice in notebooks/03_mean_reversion/tuning_mean_reversion.ipynb."""
    assert MeanReversion().params() == {
        "rsi_window": 3, "entry": 15.0, "exit": 60.0, "trend_filter": None, "max_hold": None,
    }
