"""Tests for the Ensemble strategy.

(The generic contract + look-ahead tests in test_contracts.py also run on it.)
"""
import numpy as np
import pandas as pd
import pytest

from qqq.data import load_prices, split
from qqq.evaluate import check_no_lookahead
from qqq.strategies import REGISTRY
from qqq.strategies.base import Strategy
from qqq.strategies.ensemble import MEMBERS, Ensemble


class Const(Strategy):
    """Member that always returns a fixed position (and records fit calls)."""

    def __init__(self, value, name):
        self.value, self.name, self.fitted_on = value, name, None

    def fit(self, train_prices):
        self.fitted_on = train_prices.index[-1]
        return self

    def generate_positions(self, prices):
        return pd.Series(self.value, index=prices.index, name="position")


@pytest.fixture(scope="module")
def qqq():
    return load_prices(source="csv")


@pytest.fixture(scope="module")
def fitted(qqq):
    return Ensemble().fit(split(qqq)[0])


def _toy(n=5):
    idx = pd.bdate_range("2020-01-01", periods=n, name="Date")
    c = pd.Series(100.0, index=idx)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "AdjClose": c,
                         "Volume": 1e6}, index=idx)


def test_mean_is_equal_weight_average():
    members = (Const(1.0, "a"), Const(0.0, "b"), Const(0.5, "c"), Const(0.0, "d"))
    pos = Ensemble(members=members).generate_positions(_toy())
    assert (pos == 0.375).all()


@pytest.mark.parametrize("k,expected", [(1, 1.0), (2, 1.0), (3, 0.0)])
def test_vote_counts_long_members(k, expected):
    members = (Const(1.0, "a"), Const(0.2, "b"), Const(0.0, "c"))   # 2 of 3 long
    pos = Ensemble(method="vote", min_votes=k, members=members).generate_positions(_toy())
    assert (pos == expected).all()


def test_fit_fits_every_member_on_the_given_frame():
    members = (Const(1.0, "a"), Const(0.0, "b"))
    p = _toy(10)
    Ensemble(members=members).fit(p.iloc[:6])
    assert all(m.fitted_on == p.index[5] for m in members)


def test_default_members_are_the_five_tuned_slots():
    e = Ensemble()
    assert [type(m) for m in e.members] == list(MEMBERS)
    assert [m.params() for m in e.members] == [cls().params() for cls in MEMBERS]
    assert set(e.params()["members"]) == set(REGISTRY) - {"buy_and_hold", "ensemble"}


def test_matches_average_of_independently_fitted_members(qqq, fitted):
    train = split(qqq)[0]
    expected = pd.concat([cls().fit(train).generate_positions(qqq) for cls in MEMBERS],
                         axis=1).mean(axis=1)
    np.testing.assert_allclose(fitted.generate_positions(qqq).to_numpy(), expected.to_numpy(),
                               rtol=0, atol=1e-12)


def test_positions_in_unit_interval_and_diversified(qqq, fitted):
    pos = fitted.generate_positions(qqq)
    assert pos.between(0, 1).all()
    members = fitted.member_positions(qqq).loc["2006":"2021"]
    # the ensemble is never more extreme than its most and least invested members
    assert (pos.loc["2006":"2021"] <= members.max(axis=1) + 1e-12).all()
    assert (pos.loc["2006":"2021"] >= members.min(axis=1) - 1e-12).all()


@pytest.mark.parametrize("kwargs", [dict(method="median"), dict(method="vote", min_votes=0),
                                    dict(method="vote", min_votes=6), dict(members=())])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        Ensemble(**kwargs)


@pytest.mark.parametrize("method", ["mean", "vote"])
def test_no_lookahead(method, qqq):
    check_no_lookahead(Ensemble(method=method), qqq)


def test_defaults_are_the_preregistered_design():
    assert Ensemble().params()["method"] == "mean"
    assert Ensemble().params()["min_votes"] == 3            # majority of 5
    assert Ensemble(members=(Const(1, "a"), Const(0, "b"))).min_votes == 2
