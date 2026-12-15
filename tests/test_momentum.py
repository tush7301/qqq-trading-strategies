"""Tests for strategy slot 4 - MomentumVolTarget.

(The generic contract + look-ahead tests in test_contracts.py also run on it.)
"""
import numpy as np
import pandas as pd
import pytest

from qqq.data import load_prices
from qqq.evaluate import check_no_lookahead
from qqq.strategies.momentum import MomentumVolTarget


def _prices(close):
    idx = pd.bdate_range("2020-01-01", periods=len(close), name="Date")
    c = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "AdjClose": c,
                         "Volume": 1e6}, index=idx)


@pytest.fixture(scope="module")
def qqq():
    return load_prices(source="csv")


def reference_positions(prices, lookback, skip, target_vol, vol_window, allow_short, mode):
    """Deliberately naive day-by-day re-implementation."""
    p = prices["AdjClose"].to_numpy()
    r = np.r_[np.nan, p[1:] / p[:-1] - 1]
    out = np.zeros(len(p))
    for t in range(len(p)):
        if mode == "vol_target":
            sig = 1.0
        elif t < lookback:
            sig = 0.0
        else:
            mom = p[t - skip] / p[t - lookback] - 1
            sig = 1.0 if mom > 0 else (-1.0 if allow_short else 0.0) if mom < 0 else 0.0
        scale = 1.0
        if mode != "momentum" and target_vol is not None and t >= vol_window:
            vol = np.std(r[t - vol_window + 1:t + 1], ddof=1) * np.sqrt(252)
            scale = min(1.0, target_vol / vol)
        out[t] = sig * scale
    return pd.Series(out, index=prices.index)


# ------------------------------------------------------------------ toy data ---
def test_rising_market_is_long_after_warmup():
    pos = MomentumVolTarget(lookback=5, mode="momentum").generate_positions(_prices(range(100, 120)))
    assert (pos.iloc[:5] == 0).all() and (pos.iloc[5:] == 1).all()


def test_falling_market_is_flat_or_short():
    p = _prices(range(120, 100, -1))
    flat = MomentumVolTarget(lookback=5, mode="momentum").generate_positions(p)
    short = MomentumVolTarget(lookback=5, mode="momentum", allow_short=True).generate_positions(p)
    assert (flat.iloc[5:] == 0).all() and (short.iloc[5:] == -1).all()


def test_skip_ignores_most_recent_days():
    # up for 10 days, then a sharp 3-day drop: with skip=3 the drop is ignored
    p = _prices(list(range(100, 110)) + [90, 85, 80])
    no_skip = MomentumVolTarget(lookback=10, skip=0, mode="momentum").generate_positions(p)
    skip3 = MomentumVolTarget(lookback=10, skip=3, mode="momentum").generate_positions(p)
    assert no_skip.iloc[-1] == 0 and skip3.iloc[-1] == 1


# ------------------------------------------------------------------ real QQQ ---
@pytest.mark.parametrize("kw", [
    dict(lookback=126, skip=0, target_vol=0.15, vol_window=20, allow_short=False, mode="combined"),
    dict(lookback=252, skip=21, target_vol=None, vol_window=20, allow_short=False, mode="momentum"),
    dict(lookback=63, skip=0, target_vol=0.20, vol_window=60, allow_short=True, mode="combined"),
    dict(lookback=126, skip=0, target_vol=0.15, vol_window=20, allow_short=False, mode="vol_target"),
])
def test_matches_reference_on_qqq(kw, qqq):
    got = MomentumVolTarget(**kw).generate_positions(qqq)
    exp = reference_positions(qqq, **kw)
    np.testing.assert_allclose(got.to_numpy(), exp.to_numpy(), rtol=0, atol=1e-12)


def test_vol_scaling_never_levers_or_flips(qqq):
    sig = MomentumVolTarget(mode="momentum", allow_short=True).generate_positions(qqq)
    scaled = MomentumVolTarget(mode="combined", allow_short=True, target_vol=0.15).generate_positions(qqq)
    assert (scaled.abs() <= sig.abs() + 1e-12).all()
    assert (np.sign(scaled) == np.sign(sig)).all()


def test_vol_scaling_cuts_exposure_in_crashes(qqq):
    pos = MomentumVolTarget(mode="vol_target", target_vol=0.15).generate_positions(qqq)
    assert pos.loc["2008-10-01":"2008-11-30"].mean() < 0.4   # QQQ vol ~60-80%
    assert pos.loc["2017-01-01":"2017-12-31"].mean() > 0.9   # calm year: ~fully invested


def test_target_vol_none_means_no_scaling(qqq):
    a = MomentumVolTarget(mode="combined", target_vol=None).generate_positions(qqq)
    b = MomentumVolTarget(mode="momentum").generate_positions(qqq)
    pd.testing.assert_series_equal(a, b)


@pytest.mark.parametrize("kwargs", [dict(lookback=1), dict(lookback=10, skip=10),
                                    dict(target_vol=0), dict(vol_window=1),
                                    dict(mode="breakout")])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        MomentumVolTarget(**kwargs)


@pytest.mark.parametrize("strat", [MomentumVolTarget(),
                                   MomentumVolTarget(lookback=252, skip=21, allow_short=True),
                                   MomentumVolTarget(mode="vol_target")])
def test_variants_have_no_lookahead(strat, qqq):
    check_no_lookahead(strat, qqq)


def test_defaults_match_tuning():
    """Defaults = choice in notebooks/04_momentum_vol_target/tuning.ipynb."""
    assert MomentumVolTarget().params() == {
        "lookback": 126, "skip": 0, "target_vol": 0.15, "vol_window": 20,
        "allow_short": False, "mode": "combined",
    }
