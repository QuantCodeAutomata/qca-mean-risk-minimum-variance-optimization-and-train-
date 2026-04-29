"""
Experiment 1: Mean-Risk Minimum-Variance Optimization and Train-vs-Test
Efficient Frontier Reproduction.

Reproduces the paper's mean-risk optimization demonstration using the bundled
S&P 500 price dataset. Converts prices to returns, applies a chronological
80/20 train-test split, fits a variance-based minimum-risk optimizer with an
AAPL weight cap and L2 regularization, generates an efficient frontier with
100 portfolios, and compares train and test frontier behavior.

Note on paper ambiguity: The paper's formulas reference excess returns, but
the implementation examples convert prices directly to raw returns using
prices_to_returns(). This implementation follows the example literally.

Using skfolio MeanRisk — Context7 confirmed
"""

import json
import os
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
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.preprocessing import prices_to_returns

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ── Experiment hyperparameters (from paper) ──────────────────────────────────
RISK_MEASURE = RiskMeasure.VARIANCE
OBJECTIVE = ObjectiveFunction.MINIMIZE_RISK
EFFICIENT_FRONTIER_SIZE = 100
AAPL_MAX_WEIGHT = 0.2
L2_COEF = 0.01
TEST_SIZE = 0.2


def load_and_validate_dataset() -> pd.DataFrame:
    """Load the bundled S&P 500 price dataset and validate prerequisites.

    Returns
    -------
    pd.DataFrame
        Asset price DataFrame with strictly increasing timestamps.

    Raises
    ------
    ValueError
        If AAPL is not present or timestamps are not strictly increasing.
    """
    prices = load_sp500_dataset()

    if "AAPL" not in prices.columns:
        raise ValueError(
            "AAPL not found in the bundled S&P 500 dataset. "
            "Cannot enforce the AAPL weight cap."
        )

    if not prices.index.is_monotonic_increasing:
        raise ValueError("Dataset timestamps are not strictly increasing.")

    print(f"[Exp1] Dataset loaded: {prices.shape[0]} observations, "
          f"{prices.shape[1]} assets")
    print(f"[Exp1] Date range: {prices.index[0].date()} to "
          f"{prices.index[-1].date()}")
    print(f"[Exp1] AAPL present: True")
    return prices


def convert_and_split(
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert prices to returns and split chronologically 80/20.

    Conversion happens before splitting, as required by the paper.
    No shuffling is applied to preserve temporal order.

    Parameters
    ----------
    prices : pd.DataFrame
        Asset price DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (X_train, X_test) return matrices.
    """
    # Using skfolio prices_to_returns — Context7 confirmed
    X = prices_to_returns(prices)

    print(f"[Exp1] Returns shape after conversion: {X.shape}")
    print(f"[Exp1] Returns date range: {X.index[0].date()} to "
          f"{X.index[-1].date()}")

    X_train, X_test = train_test_split(X, test_size=TEST_SIZE, shuffle=False)

    n_total = len(X)
    split_idx = len(X_train)
    print(f"[Exp1] Train size: {len(X_train)} ({split_idx}/{n_total}), "
          f"Test size: {len(X_test)}")
    print(f"[Exp1] Train period: {X_train.index[0].date()} to "
          f"{X_train.index[-1].date()}")
    print(f"[Exp1] Test period:  {X_test.index[0].date()} to "
          f"{X_test.index[-1].date()}")

    # Validate no future leakage: last train date < first test date
    assert X_train.index[-1] < X_test.index[0], (
        "Data leakage detected: train and test periods overlap."
    )
    return X_train, X_test


def build_model() -> MeanRisk:
    """Build the MeanRisk optimizer with paper-specified hyperparameters.

    Configuration (from paper):
    - Risk measure: Variance
    - Objective: Minimize Risk
    - Efficient frontier size: 100
    - AAPL max weight: 0.2
    - L2 regularization coefficient: 0.01

    Note: Long-only (min_weights=0, max_weights=1) is the skfolio default.
    The AAPL cap overrides the default upper bound for that asset only.

    Returns
    -------
    MeanRisk
        Configured but unfitted optimizer.
    """
    # Using skfolio MeanRisk — Context7 confirmed
    model = MeanRisk(
        risk_measure=RISK_MEASURE,
        objective_function=OBJECTIVE,
        efficient_frontier_size=EFFICIENT_FRONTIER_SIZE,
        max_weights={"AAPL": AAPL_MAX_WEIGHT},
        l2_coef=L2_COEF,
    )
    print(f"[Exp1] Model configured: risk={RISK_MEASURE.value}, "
          f"objective={OBJECTIVE.value}, "
          f"frontier_size={EFFICIENT_FRONTIER_SIZE}, "
          f"AAPL_max={AAPL_MAX_WEIGHT}, l2_coef={L2_COEF}")
    return model


def fit_and_evaluate(
    model: MeanRisk,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[Population, Population]:
    """Fit the model on training data and evaluate on both splits.

    Parameters
    ----------
    model : MeanRisk
        Configured optimizer.
    X_train : pd.DataFrame
        Training return matrix.
    X_test : pd.DataFrame
        Test return matrix.

    Returns
    -------
    tuple[Population, Population]
        (population_train, population_test) — same fitted portfolios
        evaluated on each split.
    """
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model.fit(X_train)
        if caught_warnings:
            for w in caught_warnings:
                print(f"[Exp1] Warning during fit: {w.message}")

    print(f"[Exp1] Model fitted. Weights shape: {model.weights_.shape}")

    # Validate frontier size
    assert model.weights_.shape[0] == EFFICIENT_FRONTIER_SIZE, (
        f"Expected {EFFICIENT_FRONTIER_SIZE} frontier portfolios, "
        f"got {model.weights_.shape[0]}"
    )

    # Validate AAPL weight cap
    aapl_idx = list(X_train.columns).index("AAPL")
    aapl_weights = model.weights_[:, aapl_idx]
    assert np.all(aapl_weights <= AAPL_MAX_WEIGHT + 1e-6), (
        f"AAPL weight cap violated: max={aapl_weights.max():.4f}"
    )
    print(f"[Exp1] AAPL weight range: [{aapl_weights.min():.4f}, "
          f"{aapl_weights.max():.4f}] (cap={AAPL_MAX_WEIGHT})")

    # Validate budget constraint (weights sum to ~1)
    weight_sums = model.weights_.sum(axis=1)
    assert np.allclose(weight_sums, 1.0, atol=1e-4), (
        f"Budget constraint violated: weight sums range "
        f"[{weight_sums.min():.6f}, {weight_sums.max():.6f}]"
    )

    # Evaluate on train (in-sample)
    population_train = model.predict(X_train)
    # Evaluate on test (out-of-sample, no refitting)
    population_test = model.predict(X_test)

    print(f"[Exp1] Train population: {len(population_train)} portfolios")
    print(f"[Exp1] Test population:  {len(population_test)} portfolios")
    return population_train, population_test


def extract_frontier_coordinates(
    population: Population,
    risk_measure: RiskMeasure = RiskMeasure.VARIANCE,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract risk and return coordinates from a population.

    Parameters
    ----------
    population : Population
        Collection of frontier portfolios.
    risk_measure : RiskMeasure
        Risk measure to use as x-axis.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (risks, returns) arrays.
    """
    risks = np.array([getattr(p, risk_measure.value.lower().replace(" ", "_"))
                      for p in population])
    returns = np.array([p.mean for p in population])
    return risks, returns


def plot_train_vs_test_frontier(
    population_train: Population,
    population_test: Population,
    save_path: Path,
) -> None:
    """Plot overlaid train and test efficient frontiers.

    Parameters
    ----------
    population_train : Population
        In-sample frontier portfolios.
    population_test : Population
        Out-of-sample frontier portfolios.
    save_path : Path
        File path to save the figure.
    """
    # Extract variance and mean for each portfolio
    train_vars = np.array([p.variance for p in population_train])
    train_means = np.array([p.mean for p in population_train])
    test_vars = np.array([p.variance for p in population_test])
    test_means = np.array([p.mean for p in population_test])

    # Annualise for readability (252 trading days)
    train_std = np.sqrt(train_vars * 252)
    test_std = np.sqrt(test_vars * 252)
    train_ret = train_means * 252
    test_ret = test_means * 252

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(train_std, train_ret, c="steelblue", s=20, alpha=0.8,
               label="Train (in-sample)")
    ax.scatter(test_std, test_ret, c="tomato", s=20, alpha=0.8,
               label="Test (out-of-sample)")
    ax.set_xlabel("Annualised Standard Deviation", fontsize=12)
    ax.set_ylabel("Annualised Mean Return", fontsize=12)
    ax.set_title(
        "Exp1: Efficient Frontier — Train vs Test\n"
        "(Minimum-Variance, L2 reg, AAPL cap=0.2)",
        fontsize=13,
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Exp1] Frontier plot saved to {save_path}")


def assess_overfitting(
    population_train: Population,
    population_test: Population,
) -> dict[str, Any]:
    """Assess whether the train frontier dominates the test frontier.

    Computes descriptive statistics comparing in-sample and out-of-sample
    performance. No statistical significance tests are applied (not specified
    in the paper).

    Parameters
    ----------
    population_train : Population
        In-sample frontier portfolios.
    population_test : Population
        Out-of-sample frontier portfolios.

    Returns
    -------
    dict[str, Any]
        Descriptive comparison metrics.
    """
    train_means = np.array([p.mean for p in population_train]) * 252
    test_means = np.array([p.mean for p in population_test]) * 252
    train_vars = np.array([p.variance for p in population_train]) * 252
    test_vars = np.array([p.variance for p in population_test]) * 252

    # Train frontier dominates if it has higher mean and/or lower variance
    mean_diff = train_means - test_means  # positive → train higher
    var_diff = train_vars - test_vars     # negative → train lower risk

    assessment = {
        "train_mean_annualised_avg": float(np.mean(train_means)),
        "test_mean_annualised_avg": float(np.mean(test_means)),
        "train_variance_annualised_avg": float(np.mean(train_vars)),
        "test_variance_annualised_avg": float(np.mean(test_vars)),
        "mean_diff_avg (train-test)": float(np.mean(mean_diff)),
        "var_diff_avg (train-test)": float(np.mean(var_diff)),
        "pct_portfolios_train_higher_return": float(
            np.mean(mean_diff > 0) * 100
        ),
        "pct_portfolios_train_lower_variance": float(
            np.mean(var_diff < 0) * 100
        ),
        "qualitative_claim_supported": bool(
            np.mean(mean_diff > 0) > 0.5 or np.mean(var_diff < 0) > 0.5
        ),
    }
    return assessment


def save_artifacts(
    prices: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model: MeanRisk,
    population_train: Population,
    population_test: Population,
    assessment: dict[str, Any],
) -> None:
    """Save all experiment artifacts to the results directory.

    Parameters
    ----------
    prices : pd.DataFrame
        Original price dataset.
    X_train : pd.DataFrame
        Training return matrix.
    X_test : pd.DataFrame
        Test return matrix.
    model : MeanRisk
        Fitted optimizer.
    population_train : Population
        In-sample frontier portfolios.
    population_test : Population
        Out-of-sample frontier portfolios.
    assessment : dict[str, Any]
        Overfitting assessment metrics.
    """
    # Dataset metadata
    metadata = {
        "skfolio_version": "0.6.0",
        "dataset": "load_sp500_dataset (bundled)",
        "n_assets": int(prices.shape[1]),
        "n_price_observations": int(prices.shape[0]),
        "price_date_start": str(prices.index[0].date()),
        "price_date_end": str(prices.index[-1].date()),
        "n_return_observations": int(len(X_train) + len(X_test)),
        "return_date_start": str(X_train.index[0].date()),
        "return_date_end": str(X_test.index[-1].date()),
        "X_train_shape": list(X_train.shape),
        "X_test_shape": list(X_test.shape),
        "train_split_idx": int(len(X_train)),
        "test_split_idx_start": int(len(X_train)),
        "model_config": {
            "risk_measure": RISK_MEASURE.value,
            "objective": OBJECTIVE.value,
            "efficient_frontier_size": EFFICIENT_FRONTIER_SIZE,
            "max_weights_AAPL": AAPL_MAX_WEIGHT,
            "l2_coef": L2_COEF,
            "min_weights_default": 0.0,
            "max_weights_default": 1.0,
            "note": (
                "Paper formulas use excess returns; implementation uses raw "
                "returns via prices_to_returns() as shown in paper examples."
            ),
        },
        "overfitting_assessment": assessment,
    }

    with open(RESULTS_DIR / "exp1_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Frontier weights
    weights_df = pd.DataFrame(
        model.weights_,
        columns=X_train.columns,
    )
    weights_df.to_csv(RESULTS_DIR / "exp1_frontier_weights.csv", index=False)

    # Train summary
    train_summary = population_train.summary(formatted=False)
    train_summary.to_csv(RESULTS_DIR / "exp1_train_summary.csv")

    # Test summary
    test_summary = population_test.summary(formatted=False)
    test_summary.to_csv(RESULTS_DIR / "exp1_test_summary.csv")

    print(f"[Exp1] Artifacts saved to {RESULTS_DIR}/")


def run_experiment() -> dict[str, Any]:
    """Run the full Experiment 1 pipeline.

    Returns
    -------
    dict[str, Any]
        Summary of results including overfitting assessment.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Mean-Risk Minimum-Variance Optimization")
    print("=" * 60)

    prices = load_and_validate_dataset()
    X_train, X_test = convert_and_split(prices)
    model = build_model()
    population_train, population_test = fit_and_evaluate(model, X_train, X_test)

    plot_train_vs_test_frontier(
        population_train,
        population_test,
        RESULTS_DIR / "exp1_frontier_train_vs_test.png",
    )

    assessment = assess_overfitting(population_train, population_test)
    print(f"\n[Exp1] Overfitting assessment:")
    for k, v in assessment.items():
        print(f"  {k}: {v}")

    save_artifacts(prices, X_train, X_test, model, population_train,
                   population_test, assessment)

    print(f"\n[Exp1] Qualitative claim supported: "
          f"{assessment['qualitative_claim_supported']}")
    print("[Exp1] Experiment 1 complete.\n")
    return assessment


if __name__ == "__main__":
    run_experiment()
