"""
Experiment 3: Walk-Forward Out-of-Sample Evaluation of Stacking Optimization
versus Equal Weight.

Reproduces the paper's time-series-aware portfolio evaluation example by
constructing a stacking optimizer with three base estimators (InverseVolatility,
MeanRisk(CVaR), HRP) and a MeanRisk(CVaR) final estimator, comparing it against
an EqualWeighted benchmark under strictly chronological WalkForward
cross-validation with train_size=252 and test_size=60.

Using skfolio StackingOptimization, WalkForward, cross_val_predict — Context7 confirmed
"""

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from skfolio import Population, RiskMeasure
from skfolio.datasets import load_sp500_dataset
from skfolio.model_selection import WalkForward, cross_val_predict
from skfolio.optimization import (
    EqualWeighted,
    HierarchicalRiskParity,
    InverseVolatility,
    MeanRisk,
    ObjectiveFunction,
    StackingOptimization,
)
from skfolio.preprocessing import prices_to_returns

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ── Experiment hyperparameters (from paper) ──────────────────────────────────
WALK_FORWARD_TRAIN_SIZE = 252
WALK_FORWARD_TEST_SIZE = 60
CVAR_RISK_MEASURE = RiskMeasure.CVAR


def load_dataset() -> pd.DataFrame:
    """Load the bundled S&P 500 price dataset and convert to returns.

    Returns
    -------
    pd.DataFrame
        Asset return matrix.
    """
    prices = load_sp500_dataset()
    X = prices_to_returns(prices)
    print(f"[Exp3] Returns shape: {X.shape}")
    print(f"[Exp3] Date range: {X.index[0].date()} to {X.index[-1].date()}")

    # Validate sufficient observations for at least one WalkForward fold
    min_required = WALK_FORWARD_TRAIN_SIZE + WALK_FORWARD_TEST_SIZE
    if len(X) < min_required:
        raise ValueError(
            f"Insufficient observations ({len(X)}) for WalkForward "
            f"(need at least {min_required})."
        )
    return X


def build_stacking_model() -> StackingOptimization:
    """Build the stacking optimizer with paper-specified estimators.

    Base estimators (from paper):
    1. InverseVolatility
    2. MeanRisk(CVaR)
    3. HierarchicalRiskParity (HRP)

    Final estimator (from paper):
    - MeanRisk(CVaR)

    Returns
    -------
    StackingOptimization
        Configured stacking optimizer.
    """
    # Using skfolio StackingOptimization — Context7 confirmed
    estimators = [
        ("inverse_volatility", InverseVolatility()),
        ("mean_risk_cvar", MeanRisk(risk_measure=CVAR_RISK_MEASURE)),
        ("hrp", HierarchicalRiskParity()),
    ]

    final_estimator = MeanRisk(risk_measure=CVAR_RISK_MEASURE)

    model_stacking = StackingOptimization(
        estimators=estimators,
        final_estimator=final_estimator,
    )
    print(f"[Exp3] StackingOptimization configured:")
    print(f"  Base estimators: InverseVolatility, MeanRisk(CVaR), HRP")
    print(f"  Final estimator: MeanRisk(CVaR)")
    return model_stacking


def build_walk_forward_cv() -> WalkForward:
    """Build the WalkForward cross-validator with paper-specified parameters.

    Returns
    -------
    WalkForward
        Configured walk-forward splitter with train_size=252, test_size=60.
    """
    # Using skfolio WalkForward — Context7 confirmed
    cv = WalkForward(
        train_size=WALK_FORWARD_TRAIN_SIZE,
        test_size=WALK_FORWARD_TEST_SIZE,
    )
    print(f"[Exp3] WalkForward configured: "
          f"train_size={WALK_FORWARD_TRAIN_SIZE}, "
          f"test_size={WALK_FORWARD_TEST_SIZE}")
    return cv


def validate_walk_forward_folds(X: pd.DataFrame, cv: WalkForward) -> int:
    """Validate that all folds have the correct sizes.

    Parameters
    ----------
    X : pd.DataFrame
        Return matrix.
    cv : WalkForward
        Walk-forward splitter.

    Returns
    -------
    int
        Number of folds.
    """
    folds = list(cv.split(X))
    n_folds = len(folds)
    print(f"[Exp3] Number of WalkForward folds: {n_folds}")

    for i, (train_idx, test_idx) in enumerate(folds):
        assert len(train_idx) == WALK_FORWARD_TRAIN_SIZE, (
            f"Fold {i}: expected train_size={WALK_FORWARD_TRAIN_SIZE}, "
            f"got {len(train_idx)}"
        )
        assert len(test_idx) == WALK_FORWARD_TEST_SIZE, (
            f"Fold {i}: expected test_size={WALK_FORWARD_TEST_SIZE}, "
            f"got {len(test_idx)}"
        )
        # Validate chronological order: all train indices < all test indices
        assert max(train_idx) < min(test_idx), (
            f"Fold {i}: train and test indices overlap (data leakage)."
        )

    print(f"[Exp3] All {n_folds} folds validated: "
          f"train={WALK_FORWARD_TRAIN_SIZE}, test={WALK_FORWARD_TEST_SIZE}")
    return n_folds


def run_cross_val_predict(
    model_stacking: StackingOptimization,
    benchmark: EqualWeighted,
    X: pd.DataFrame,
    cv: WalkForward,
) -> tuple[Any, Any]:
    """Run walk-forward cross-validated prediction for both strategies.

    Parameters
    ----------
    model_stacking : StackingOptimization
        Stacking optimizer.
    benchmark : EqualWeighted
        Equal-weight benchmark.
    X : pd.DataFrame
        Full return matrix for walk-forward evaluation.
    cv : WalkForward
        Walk-forward splitter.

    Returns
    -------
    tuple[Any, Any]
        (pred_stacking, pred_benchmark) — MultiPeriodPortfolio objects.
    """
    print("[Exp3] Running cross_val_predict for stacking model...")
    with warnings.catch_warnings(record=True) as w_stacking:
        warnings.simplefilter("always")
        pred_stacking = cross_val_predict(model_stacking, X, cv=cv)
    if w_stacking:
        print(f"[Exp3] Stacking warnings: {len(w_stacking)}")

    print("[Exp3] Running cross_val_predict for EqualWeighted benchmark...")
    with warnings.catch_warnings(record=True) as w_bench:
        warnings.simplefilter("always")
        pred_benchmark = cross_val_predict(benchmark, X, cv=cv)
    if w_bench:
        print(f"[Exp3] Benchmark warnings: {len(w_bench)}")

    pred_stacking.name = "Stacking (CVaR)"
    pred_benchmark.name = "Equal Weight"

    print(f"[Exp3] Stacking prediction type: {type(pred_stacking).__name__}")
    print(f"[Exp3] Benchmark prediction type: {type(pred_benchmark).__name__}")
    return pred_stacking, pred_benchmark


def generate_summary(
    pred_stacking: Any,
    pred_benchmark: Any,
) -> pd.DataFrame:
    """Generate comparative summary for both strategies.

    Parameters
    ----------
    pred_stacking : MultiPeriodPortfolio
        Stacking out-of-sample predictions.
    pred_benchmark : MultiPeriodPortfolio
        Benchmark out-of-sample predictions.

    Returns
    -------
    pd.DataFrame
        Comparative summary table.
    """
    # Using skfolio Population.summary — Context7 confirmed
    population = Population([pred_stacking, pred_benchmark])
    summary = population.summary(formatted=False)
    print(f"\n[Exp3] Comparative Summary:")
    print(summary.to_string())
    return summary


def plot_cumulative_returns(
    pred_stacking: Any,
    pred_benchmark: Any,
    save_path: Path,
) -> None:
    """Plot cumulative out-of-sample returns for both strategies.

    Parameters
    ----------
    pred_stacking : MultiPeriodPortfolio
        Stacking out-of-sample predictions.
    pred_benchmark : MultiPeriodPortfolio
        Benchmark out-of-sample predictions.
    save_path : Path
        File path to save the figure.
    """
    stacking_returns = np.asarray(pred_stacking)
    benchmark_returns = np.asarray(pred_benchmark)

    stacking_cumret = np.cumprod(1 + stacking_returns) - 1
    benchmark_cumret = np.cumprod(1 + benchmark_returns) - 1

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(stacking_cumret, label="Stacking (CVaR)", color="steelblue",
            linewidth=1.5)
    ax.plot(benchmark_cumret, label="Equal Weight", color="tomato",
            linewidth=1.5, linestyle="--")
    ax.set_xlabel("Walk-Forward Test Observations", fontsize=12)
    ax.set_ylabel("Cumulative Return", fontsize=12)
    ax.set_title(
        "Exp3: Walk-Forward Out-of-Sample Cumulative Returns\n"
        f"(train={WALK_FORWARD_TRAIN_SIZE}, test={WALK_FORWARD_TEST_SIZE})",
        fontsize=13,
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Exp3] Cumulative returns plot saved to {save_path}")


def save_artifacts(
    X: pd.DataFrame,
    n_folds: int,
    pred_stacking: Any,
    pred_benchmark: Any,
    summary: pd.DataFrame,
) -> None:
    """Save all experiment artifacts.

    Parameters
    ----------
    X : pd.DataFrame
        Full return matrix used for walk-forward evaluation.
    n_folds : int
        Number of walk-forward folds.
    pred_stacking : MultiPeriodPortfolio
        Stacking predictions.
    pred_benchmark : MultiPeriodPortfolio
        Benchmark predictions.
    summary : pd.DataFrame
        Comparative summary table.
    """
    metadata = {
        "skfolio_version": "0.6.0",
        "dataset": "load_sp500_dataset (bundled)",
        "input_shape": list(X.shape),
        "walk_forward_train_size": WALK_FORWARD_TRAIN_SIZE,
        "walk_forward_test_size": WALK_FORWARD_TEST_SIZE,
        "n_folds": n_folds,
        "stacking_base_estimators": [
            "InverseVolatility",
            "MeanRisk(CVaR)",
            "HierarchicalRiskParity",
        ],
        "stacking_final_estimator": "MeanRisk(CVaR)",
        "benchmark": "EqualWeighted",
        "stacking_sharpe": float(pred_stacking.annualized_sharpe_ratio),
        "benchmark_sharpe": float(pred_benchmark.annualized_sharpe_ratio),
        "stacking_mean_return": float(pred_stacking.annualized_mean),
        "benchmark_mean_return": float(pred_benchmark.annualized_mean),
    }

    with open(RESULTS_DIR / "exp3_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    summary.to_csv(RESULTS_DIR / "exp3_comparative_summary.csv")

    # Save return series
    pd.Series(np.asarray(pred_stacking), name="stacking_returns").to_csv(
        RESULTS_DIR / "exp3_stacking_returns.csv", index=False
    )
    pd.Series(np.asarray(pred_benchmark), name="benchmark_returns").to_csv(
        RESULTS_DIR / "exp3_benchmark_returns.csv", index=False
    )
    print(f"[Exp3] Artifacts saved to {RESULTS_DIR}/")


def run_experiment() -> dict[str, Any]:
    """Run the full Experiment 3 pipeline.

    Returns
    -------
    dict[str, Any]
        Summary of results.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Walk-Forward Stacking vs Equal Weight")
    print("=" * 60)

    X = load_dataset()
    model_stacking = build_stacking_model()
    benchmark = EqualWeighted()
    cv = build_walk_forward_cv()
    n_folds = validate_walk_forward_folds(X, cv)

    pred_stacking, pred_benchmark = run_cross_val_predict(
        model_stacking, benchmark, X, cv
    )

    summary = generate_summary(pred_stacking, pred_benchmark)

    plot_cumulative_returns(
        pred_stacking,
        pred_benchmark,
        RESULTS_DIR / "exp3_cumulative_returns.png",
    )

    save_artifacts(X, n_folds, pred_stacking, pred_benchmark, summary)

    result = {
        "n_folds": n_folds,
        "stacking_annualized_sharpe": float(
            pred_stacking.annualized_sharpe_ratio
        ),
        "benchmark_annualized_sharpe": float(
            pred_benchmark.annualized_sharpe_ratio
        ),
        "walk_forward_operational": True,
    }
    print(f"\n[Exp3] Stacking Sharpe: "
          f"{result['stacking_annualized_sharpe']:.4f}")
    print(f"[Exp3] Benchmark Sharpe: "
          f"{result['benchmark_annualized_sharpe']:.4f}")
    print("[Exp3] Experiment 3 complete.\n")
    return result


if __name__ == "__main__":
    run_experiment()
