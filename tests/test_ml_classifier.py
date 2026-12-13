"""Classifier regressions on synthetic prices; no test-period performance checks."""

import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from qqq import config
from qqq.backtest import run_backtest
from qqq.data import synthetic_prices
from qqq.strategies import ml_classifier
from qqq.strategies.base import validate_positions
from qqq.strategies.ml_classifier import MLClassifierStrategy


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices("2010-01-01", "2013-12-31")


@pytest.fixture(scope="module", params=["logistic", "gbm"])
def fitted(request, prices):
    return MLClassifierStrategy(model=request.param, horizon=5).fit(prices.iloc[:600])


@pytest.mark.parametrize("horizon", [1, 5])
def test_labels_are_aligned_and_stop_at_training_boundary(prices, monkeypatch, horizon):
    learner = Mock()
    learner.fit.return_value = learner
    monkeypatch.setattr(ml_classifier, "make_pipeline", lambda *args: learner)
    train = prices.iloc[:600]
    MLClassifierStrategy(model="logistic", horizon=horizon).fit(train)
    X, y = learner.fit.call_args.args

    # 252 rows of indicator warm-up; the last h labels need unavailable prices.
    pd.testing.assert_index_equal(X.index, train.index[252:-horizon])
    expected = [
        int(train.AdjClose.iloc[i + horizon] > train.AdjClose.iloc[i])
        for i in range(252, len(train) - horizon)
    ]
    assert y.tolist() == expected
    pd.testing.assert_index_equal(y.index, X.index)
    assert X.shape[1] == 17  # the target must not enter the feature panel


def test_scaler_uses_only_labeled_training_rows(prices):
    train = prices.iloc[:600]
    strategy = MLClassifierStrategy(model="logistic", horizon=5).fit(train)
    scaler = strategy.model.named_steps["standardscaler"]
    expected = ml_classifier.F.technical_indicators(train).iloc[252:-5]
    np.testing.assert_allclose(scaler.mean_, expected.mean().to_numpy())
    assert scaler.n_samples_seen_ == len(expected)
    before = scaler.mean_.copy()
    strategy.generate_positions(prices)
    np.testing.assert_array_equal(scaler.mean_, before)


def test_predictions_preserve_contract_and_warmup(fitted, prices):
    positions = fitted.generate_positions(prices)
    validate_positions(positions, prices)
    assert positions.isin([0.0, 1.0]).all()
    assert positions.iloc[:252].eq(0).all()
    assert fitted.generate_positions(prices.iloc[:100]).eq(0).all()
    assert fitted.generate_positions(prices.iloc[:0]).empty


def test_predictions_ignore_future_rows_and_do_not_refit(fitted, prices, monkeypatch):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("Generating positions must not refit the model")

    monkeypatch.setattr(fitted.model, "fit", unexpected_fit)
    full = fitted.generate_positions(prices)
    changed = prices.copy()
    changed.loc[changed.index[750] :, "AdjClose"] *= 2
    pd.testing.assert_series_equal(full.iloc[:750], fitted.generate_positions(changed).iloc[:750])
    pd.testing.assert_series_equal(full.iloc[:750], fitted.generate_positions(prices.iloc[:750]))


def test_same_seed_reproduces_predictions(fitted, prices):
    repeated = MLClassifierStrategy(**fitted.params()).fit(prices.iloc[:600])
    pd.testing.assert_series_equal(
        fitted.generate_positions(prices), repeated.generate_positions(prices)
    )


@pytest.mark.parametrize("probability,expected", [(0.5, 0.0), (0.75, 1.0)])
def test_threshold_is_strict_and_signals_are_not_shifted(prices, probability, expected):
    strategy = MLClassifierStrategy(threshold=0.5)
    strategy.model = Mock()
    strategy.model.predict_proba.side_effect = lambda X: np.tile(
        [1 - probability, probability], (len(X), 1)
    )
    positions = strategy.generate_positions(prices)
    assert positions.iloc[252:].eq(expected).all()  # includes unknown-target tail rows
    result = run_backtest(prices, positions, cost_bps=0, cash_rate=None)
    assert result.returns.iloc[:253].eq(0).all()
    assert result.returns.iloc[253] == pytest.approx(
        expected * (prices.AdjClose.iloc[253] / prices.AdjClose.iloc[252] - 1)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "unknown"},
        {"horizon": 0},
        {"horizon": -1},
        {"horizon": 1.5},
        {"horizon": True},
        {"threshold": -0.1},
        {"threshold": 1.1},
        {"threshold": np.nan},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        MLClassifierStrategy(**kwargs)


def test_predicting_before_fit_is_an_error(prices):
    with pytest.raises(ValueError, match="Call fit"):
        MLClassifierStrategy().generate_positions(prices)


@pytest.mark.parametrize("kind", ["short", "one_class", "no_targets"])
def test_unusable_training_data_is_an_error(prices, kind):
    train = prices.iloc[:100] if kind == "short" else prices.iloc[:600].copy()
    if kind == "one_class":
        train["AdjClose"] = np.arange(1.0, len(train) + 1)
    horizon = len(train) if kind == "no_targets" else 1
    with pytest.raises(ValueError, match="both return classes"):
        MLClassifierStrategy(horizon=horizon).fit(train)


def test_defaults_match_documented_selection():
    path = config.ROOT / "notebooks/05_ml_classifier/tuning_results.json"
    selected = json.loads(path.read_text(encoding="utf-8"))["selected_params"]
    assert MLClassifierStrategy().params() == selected
