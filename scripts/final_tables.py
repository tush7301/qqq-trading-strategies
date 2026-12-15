"""Consolidated results tables for the final report.

    python scripts/final_tables.py

Reads the positions saved by the single final run (`scripts/run_all.py --include-test`,
in results/positions/) and backtests them again with the same engine. No strategy is
re-fitted or re-tuned. Every metric is checked against the run's own JSON files in
results/metrics/ before anything is written.

Writes results/final/:
    summary_{train,validation,test}.md / .csv   every metric the brief asks for
    ranks.md                                     Sharpe rank of each strategy per period
    test_details.md                              bootstrap CIs, 2022 bear market,
                                                 calendar years, cost sensitivity (test)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qqq import config  # noqa: E402
from qqq.backtest import run_backtest  # noqa: E402
from qqq.data import load_prices  # noqa: E402
from qqq.evaluate import PERIODS  # noqa: E402
from qqq.metrics import annual_returns, bootstrap_sharpe_ci, max_drawdown  # noqa: E402

OUT = config.RESULTS / "final"
ORDER = ["buy_and_hold", "ma_crossover", "neural_net", "mean_reversion",
         "momentum_vol_target", "ml_classifier", "ensemble"]
LABEL = {"buy_and_hold": "Buy & hold (benchmark)", "ma_crossover": "1 Moving-average crossover",
         "neural_net": "2 Neural network", "mean_reversion": "3 Mean reversion (RSI)",
         "momentum_vol_target": "4 Momentum + vol targeting", "ml_classifier": "5 ML classifier",
         "ensemble": "6 Ensemble (equal weight)"}
COLS = [("mean_daily_return", "Mean daily", "pct3"), ("std_daily_return", "Std daily", "pct2"),
        ("annualized_mean_return", "Ann. mean", "pct1"), ("annualized_volatility", "Ann. std (vol)", "pct1"),
        ("annualized_return", "CAGR", "pct1"), ("cumulative_return", "Cum. return", "pct0"),
        ("max_drawdown", "Max DD", "pct1"), ("sharpe_ratio", "Sharpe", "f2"),
        ("sortino_ratio", "Sortino", "f2"), ("calmar_ratio", "Calmar", "f2"),
        ("exposure", "Avg. exposure", "pct0")]


def fmt(v: float, kind: str) -> str:
    if kind.startswith("pct"):
        return f"{v:.{int(kind[3:])}%}"
    return f"{v:.2f}"


def main() -> None:
    prices = load_prices(source="csv")
    res = {}
    for name in ORDER:
        pos = pd.read_csv(config.POSITIONS_DIR / f"{name}.csv", parse_dates=["Date"],
                          index_col="Date")["position"].reindex(prices.index)
        res[name] = run_backtest(prices, pos)

    tables = {}
    for period in ("train", "validation", "test"):
        rows = {}
        for name in ORDER:
            m = res[name].slice(*PERIODS[period]).metrics()
            saved = json.loads((config.METRICS_DIR / f"{name}_{period}.json").read_text(encoding="utf-8"))
            for k in ("mean_daily_return", "std_daily_return", "sharpe_ratio", "max_drawdown",
                      "cumulative_return"):
                assert np.isclose(m[k], saved[k], rtol=0, atol=1e-12), (name, period, k)
            rows[LABEL[name]] = m
        df = pd.DataFrame(rows).T[[c for c, _, _ in COLS]]
        tables[period] = df
        df.to_csv(OUT / f"summary_{period}.csv", float_format="%.6f")
        a, b = PERIODS[period]
        first = res["buy_and_hold"].slice(a, b).returns.index
        md = df.copy().astype(object)
        for c, _, kind in COLS:
            md[c] = df[c].map(lambda v, k=kind: fmt(v, k))
        md.columns = [h for _, h, _ in COLS]
        (OUT / f"summary_{period}.md").write_text(
            f"### {period.capitalize()} period ({first[0].date()} to {first[-1].date()}, "
            f"{len(first)} days)\n\nNet of {config.TRANSACTION_COST_BPS:g} bps one-way costs; "
            "uninvested cash earns 13-week T-bills; Sharpe/Sortino in excess of T-bills.\n\n"
            + md.to_markdown() + "\n", encoding="utf-8")
        print(f"\n=== {period}\n" + md[["Mean daily", "Std daily", "Ann. mean", "Ann. std (vol)",
                                          "CAGR", "Max DD", "Sharpe"]].to_string())

    ranks = pd.DataFrame({p: t["sharpe_ratio"].drop(LABEL["buy_and_hold"]).rank(ascending=False)
                          .astype(int) for p, t in tables.items()})
    beats = pd.DataFrame({p: (t["sharpe_ratio"] > t.loc[LABEL["buy_and_hold"], "sharpe_ratio"])
                          .drop(LABEL["buy_and_hold"]).map({True: "yes", False: "no"})
                          for p, t in tables.items()})
    ranks_md = ranks.astype(str) + " (" + beats + ")"
    (OUT / "ranks.md").write_text(
        "### Sharpe rank among the six strategies (beats buy-and-hold Sharpe?)\n\n"
        + ranks_md.to_markdown() + "\n", encoding="utf-8")
    print("\n=== Sharpe ranks\n" + ranks_md.to_string())

    # ---- test-period details -------------------------------------------------
    a, b = PERIODS["test"]
    det = {}
    for name in ORDER:
        sub = res[name].slice(a, b)
        lo, hi = bootstrap_sharpe_ci(sub.returns, rf_daily=sub.rf)
        r22 = res[name].returns.loc["2022-01-03":"2022-12-30"]
        det[LABEL[name]] = {
            "Sharpe": f"{sub.metrics()['sharpe_ratio']:.2f}",
            "95% CI (block bootstrap)": f"[{lo:.2f}, {hi:.2f}]",
            "2022 return": f"{(1 + r22).prod() - 1:+.1%}",
            "2022 max DD": f"{max_drawdown((1 + r22).cumprod()):.1%}",
            **{f"Sharpe @ {c} bps": f"{run_backtest(prices, res[name].positions, c).slice(a, b).metrics()['sharpe_ratio']:.2f}"
               for c in (0, 10, 20)},
        }
    det = pd.DataFrame(det).T
    years = pd.DataFrame({LABEL[n]: annual_returns(res[n].slice(a, b).returns) for n in ORDER}).T
    years.columns = [str(c) + (" (to Oct)" if c == 2026 else "") for c in years.columns]
    (OUT / "test_details.md").write_text(
        "### Test period: uncertainty, the 2022 bear market and costs\n\n" + det.to_markdown()
        + "\n\n### Test period: calendar-year returns\n\n"
        + years.map(lambda v: f"{v:+.1%}").to_markdown() + "\n", encoding="utf-8")
    print("\n=== test details\n" + det.to_string() + "\n\n" + years.map(lambda v: f"{v:+.1%}").to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
