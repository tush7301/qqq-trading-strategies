"""Ensemble diagnostics (train + validation only; the test period is never touched).

    python notebooks/06_ensemble/ensemble_analysis.py

Prints the comparison tables and member correlations used in report section 4.6
and writes figures to notebooks/06_ensemble/figures/.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qqq import config  # noqa: E402
from qqq.data import load_prices  # noqa: E402
from qqq.evaluate import PERIODS, backtest_strategy  # noqa: E402
from qqq.metrics import drawdown_series  # noqa: E402
from qqq.strategies import REGISTRY  # noqa: E402
from qqq.strategies.ensemble import Ensemble  # noqa: E402

FIG = Path(__file__).resolve().parent / "figures"
MEMBERS = ["ma_crossover", "neural_net", "mean_reversion", "momentum_vol_target", "ml_classifier"]
LABELS = {"ma_crossover": "MA crossover", "neural_net": "Neural net", "mean_reversion": "Mean reversion",
          "momentum_vol_target": "Momentum", "ml_classifier": "ML classifier",
          "ensemble": "Ensemble (equal weight)", "buy_and_hold": "Buy & hold"}


def main() -> None:
    warnings.filterwarnings("ignore")
    FIG.mkdir(parents=True, exist_ok=True)
    prices = load_prices(source="csv", end=config.VALIDATION_END)
    res = {n: backtest_strategy(REGISTRY[n](), prices) for n in MEMBERS + ["buy_and_hold"]}
    res["ensemble"] = backtest_strategy(Ensemble(), prices)
    res["ensemble_vote"] = backtest_strategy(Ensemble(method="vote"), prices)

    cols = ["annualized_return", "annualized_volatility", "sharpe_ratio", "max_drawdown", "exposure"]
    for p in ("train", "validation"):
        t = pd.DataFrame({k: r.slice(*PERIODS[p]).metrics() for k, r in res.items()}).T[cols]
        print(f"\n=== {p}\n" + t.sort_values("sharpe_ratio", ascending=False).round(3).to_string())

    corr = {p: pd.DataFrame({LABELS[k]: res[k].slice(*PERIODS[p]).returns for k in MEMBERS}).corr()
            for p in ("train", "validation")}
    for p, c in corr.items():
        print(f"\nmean pairwise correlation ({p}): {c.values[np.triu_indices(5, 1)].mean():.2f}")
    print(corr["train"].round(2).to_string())

    # Figure 1: correlation heat map (train)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    c = corr["train"]
    im = ax.imshow(c.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(5), c.columns, rotation=35, ha="right")
    ax.set_yticks(range(5), c.index)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{c.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if c.values[i, j] > 0.7 else "black", fontsize=9)
    ax.set_title("Correlation of daily strategy returns (train)", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "member_correlation.png", dpi=150)
    plt.close(fig)

    # Figure 2: growth of $1 and drawdowns, ensemble vs members vs buy-and-hold
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    for k in MEMBERS:
        a1.plot((1 + res[k].returns).cumprod(), lw=0.9, alpha=0.55, label=LABELS[k])
    a1.plot((1 + res["buy_and_hold"].returns).cumprod(), color="black", ls="--", lw=1.6, label="Buy & hold")
    a1.plot((1 + res["ensemble"].returns).cumprod(), color="tab:red", lw=2.2, label=LABELS["ensemble"])
    a1.set_yscale("log")
    a1.axvspan(pd.Timestamp(config.VALIDATION_START), pd.Timestamp(config.VALIDATION_END),
               color="grey", alpha=0.1)
    a1.legend(frameon=False, fontsize=8, ncol=2)
    a1.set_title("Growth of $1, 2005-2021 (validation shaded)", loc="left", fontsize=10)
    for k, kw in (("buy_and_hold", dict(color="black", ls="--")), ("ensemble", dict(color="tab:red", lw=1.6))):
        a2.plot(drawdown_series(res[k].returns), label=LABELS[k], **kw)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a2.set_title("Drawdowns", loc="left", fontsize=10)
    a2.legend(frameon=False, fontsize=8)
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "ensemble_vs_members.png", dpi=150)
    plt.close(fig)
    print(f"\nfigures written to {FIG}")


if __name__ == "__main__":
    main()
