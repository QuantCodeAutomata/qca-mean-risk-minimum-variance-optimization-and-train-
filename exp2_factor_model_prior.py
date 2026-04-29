"""
Experiment 2: Factor-Model Prior Integration in Mean-Risk Optimization.

Reproduces the paper's factor-model prior example by combining bundled asset
prices and factor prices, jointly converting them into aligned return matrices,
splitting chronologically into 80/20 train-test sets, constructing a
factor-model prior with a regression-based loading matrix estimated using
Ridge regression with alpha=0.1, and fitting the same variance-based MeanRisk
optimizer used in Experiment 1.

Using skfolio FactorModel, LoadingMatrixRegression, MeanRisk — Context7 confirmed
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
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from skfolio import Population, RiskMeasure
from skfolio.datasets import load_factors_dataset, load_sp500_dataset
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.preprocessing import prices_to_returns
from skfolio.prior import EmpiricalPrior, FactorModel, LoadingMatrixRegression

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ── Experiment hyperparameters (from paper) ──────────────────────────────────
RISK_MEASURE = RiskMeasure.VARIANCE
OBJECTIVE = ObjectiveFunction.MINIMIZE_RISK
EFFICIENT_FRONTIER_SIZE = 100
AAPL_MAX_WEIGHT = 0.2
L2_COEF = 0.01
RIDGE_ALPHA = 0.1
TEST_SIZE = 0.2


def load_and_align_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate both asset and factor price datasets.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (asset_prices, factor_prices) DataFrames.

    Raises
    ------
    ValueError
        If AAPL is missing or timestamps cannot be aligned.
    """
    asset_prices = load_sp500_dataset()
    factor_prices = load_factors_dataset()

    if "AAPL" not in asset_prices.columns:
        raise ValueError("AAPL not found in asset dataset.")

    print(f"[Exp2] Asset prices: {asset_prices.shape}, "
          f"range {asset_prices.index[0].date()} to "
          f"{asset_prices.index[-1].date()}")
    print(f"[Exp2] Factor prices: {factor_prices.shape}, "
          f"range {factor_prices.index[0].date()} to "
          f"{factor_prices.index[-1].date()}")
    print(f"[Exp2] Factor names: {list(factor_prices.columns)}")
    return asset_prices, factor_prices


def convert_and_split(
    asset_prices: pd.DataFrame,
    factor_prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert prices to returns and split chronologically 80/20.

    Uses skfolio's prices_to_returns with factor prices to produce aligned
    asset return matrix X and factor return matrix y.

    Parameters
    ----------
    asset_prices : pd.DataFrame
        Asset price DataFrame.
    factor_prices : pd.DataFrame
        Factor price DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (X_train, X_test, y_train, y_test)
    """
    # Using skfolio prices_to_returns with factor alignment — Context7 confirmed
    X, y = prices_to_returns(asset_prices, factor_prices)

    print(f"[Exp2] Aligned asset returns: {X.shape}")
    print(f"[Exp2] Aligned factor returns: {y.shape}")
    print(f"[Exp2] Aligned date range: {X.index[0].date()} to "
          f"{X.index[-1].date()}")

    # Validate alignment
    assert len(X) == len(y), "Asset and factor return matrices are misaligned."
    assert (X.index == y.index).all(), "Index mismatch between X and y."

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, shuffle=False
    )

    print(f"[Exp2] Train: X={X_train.shape}, y={y_train.shape}")
    print(f"[Exp2] Test:  X={X_test.shape}, y={y_test.shape}")
    print(f"[Exp2] Train period: {X_train.index[0].date()} to "
          f"{X_train.index[-1].date()}")
    print(f"[Exp2] Test period:  {X_test.index[0].date()} to "
          f"{X_test.index[-1].date()}")

    # Validate no future leakage
    assert X_train.index[-1] < X_test.index[0], (
        "Data leakage: train and test periods overlap."
    )
    return X_train, X_test, y_train, y_test


def build_factor_model_prior() -> FactorModel:
    """Build the FactorModel prior with Ridge regression loading matrix.

    Configuration (from paper):
    - Loading matrix estimator: Ridge regression with alpha=0.1
    - Factor prior: default (EmpiricalPrior on factors)

    Returns
    -------
    FactorModel
        Configured factor model prior estimator.
    """
    # Using skfolio FactorModel + LoadingMatrixRegression — Context7 confirmed
    loading_matrix_estimator = LoadingMatrixRegression(
        linear_regressor=Ridge(alpha=RIDGE_ALPHA)
    )
    factor_prior = FactorModel(
        loading_matrix_estimator=loading_matrix_estimator,
    )
    print(f"[Exp2] FactorModel prior configured with Ridge(alpha={RIDGE_ALPHA})")
    return factor_prior


def build_model(factor_prior: FactorModel) -> MeanRisk:
    """Build the MeanRisk optimizer with factor-model prior.

    Uses the same hyperparameters as Experiment 1 with the factor prior
    replacing the default empirical prior.

    Parameters
    ----------
    factor_prior : FactorModel
        Configured factor model prior estimator.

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
        prior_estimator=factor_prior,
    )
    print(f"[Exp2] MeanRisk model configured with FactorModel prior")
    return model


def fit_and_evaluate(
    model: MeanRisk,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
) -> tuple[Population, Population]:
    """Fit the model on training data and evaluate on both splits.

    Parameters
    ----------
    model : MeanRisk
        Configured optimizer.
    X_train : pd.DataFrame
        Training asset return matrix.
    X_test : pd.DataFrame
        Test asset return matrix.
    y_train : pd.DataFrame
        Training factor return matrix.
    y_test : pd.DataFrame
        Test factor return matrix.

    Returns
    -------
    tuple[Population, Population]
        (population_train, population_test)
    """
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        # Fit uses only training data (X_train, y_train)
        model.fit(X_train, y_train)
        if caught_warnings:
            for w in caught_warnings:
                print(f"[Exp2] Warning during fit: {w.message}")

    print(f"[Exp2] Model fitted. Weights shape: {model.weights_.shape}")

    # Validate AAPL weight cap
    aapl_idx = list(X_train.columns).index("AAPL")
    aapl_weights = model.weights_[:, aapl_idx]
    assert np.all(aapl_weights <= AAPL_MAX_WEIGHT + 1e-6), (
        f"AAPL weight cap violated: max={aapl_weights.max():.4f}"
    )
    print(f"[Exp2] AAPL weight range: [{aapl_weights.min():.4f}, "
          f"{aapl_weights.max():.4f}]")

    # Validate budget constraint
    weight_sums = model.weights_.sum(axis=1)
    assert np.allclose(weight_sums, 1.0, atol=1e-4), (
        f"Budget constraint violated: sums range "
        f"[{weight_sums.min():.6f}, {weight_sums.max():.6f}]"
    )

    # In-sample evaluation
    population_train = model.predict(X_train)
    # Out-of-sample evaluation (no refitting)
    population_test = model.predict(X_test)

    print(f"[Exp2] Train population: {len(population_train)} portfolios")
    print(f"[Exp2] Test population:  {len(population_test)} portfolios")
    return population_train, population_test


def plot_factor_model_frontier(
    population_train: Population,
    population_test: Population,
    save_path: Path,
) -> None:
    """Plot train vs test efficient frontier for the factor model.

    Parameters
    ----------
    population_train : Population
        In-sample frontier portfolios.
    population_test : Population
        Out-of-sample frontier portfolios.
    save_path : Path
        File path to save the figure.
    """
    train_std = np.array([np.sqrt(p.variance * 252) for p in population_train])
    train_ret = np.array([p.mean * 252 for p in population_train])
    test_std = np.array([np.sqrt(p.variance * 252) for p in population_test])
    test_ret = np.array([p.mean * 252 for p in population_test])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(train_std, train_ret, c="steelblue", s=20, alpha=0.8,
               label="Train (in-sample)")
    ax.scatter(test_std, test_ret, c="tomato", s=20, alpha=0.8,
               label="Test (out-of-sample)")
    ax.set_xlabel("Annualised Standard Deviation", fontsize=12)
    ax.set_ylabel("Annualised Mean Return", fontsize=12)
    ax.set_title(
        "Exp2: Factor-Model Prior — Efficient Frontier Train vs Test\n"
        f"(Ridge alpha={RIDGE_ALPHA}, AAPL cap={AAPL_MAX_WEIGHT})",
        fontsize=13,
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Exp2] Frontier plot saved to {save_path}")


def save_artifacts(
    asset_prices: pd.DataFrame,
    factor_prices: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.DataFrame,
    y_test: pd.DataFrame,
    model: MeanRisk,
    population_train: Population,
    population_test: Population,
) -> None:
    """Save all experiment artifacts.

    Parameters
    ----------
    asset_prices : pd.DataFrame
        Original asset price dataset.
    factor_prices : pd.DataFrame
        Original factor price dataset.
    X_train, X_test : pd.DataFrame
        Asset return train/test splits.
    y_train, y_test : pd.DataFrame
        Factor return train/test splits.
    model : MeanRisk
        Fitted optimizer.
    population_train, population_test : Population
        In/out-of-sample frontier portfolios.
    """
    metadata = {
        "skfolio_version": "0.6.0",
        "asset_dataset": "load_sp500_dataset (bundled)",
        "factor_dataset": "load_factors_dataset (bundled)",
        "n_assets": int(asset_prices.shape[1]),
        "n_factors": int(factor_prices.shape[1]),
        "factor_names": list(factor_prices.columns),
        "aligned_n_observations": int(len(X_train) + len(X_test)),
        "X_train_shape": list(X_train.shape),
        "X_test_shape": list(X_test.shape),
        "y_train_shape": list(y_train.shape),
        "y_test_shape": list(y_test.shape),
        "model_config": {
            "risk_measure": RISK_MEASURE.value,
            "objective": OBJECTIVE.value,
            "efficient_frontier_size": EFFICIENT_FRONTIER_SIZE,
            "max_weights_AAPL": AAPL_MAX_WEIGHT,
            "l2_coef": L2_COEF,
            "prior_estimator": "FactorModel",
            "loading_matrix_estimator": "LoadingMatrixRegression",
            "linear_regressor": f"Ridge(alpha={RIDGE_ALPHA})",
        },
    }

    with open(RESULTS_DIR / "exp2_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    weights_df = pd.DataFrame(model.weights_, columns=X_train.columns)
    weights_df.to_csv(RESULTS_DIR / "exp2_frontier_weights.csv", index=False)

    population_train.summary(formatted=False).to_csv(
        RESULTS_DIR / "exp2_train_summary.csv"
    )
    population_test.summary(formatted=False).to_csv(
        RESULTS_DIR / "exp2_test_summary.csv"
    )
    print(f"[Exp2] Artifacts saved to {RESULTS_DIR}/")


def run_experiment() -> dict[str, Any]:
    """Run the full Experiment 2 pipeline.

    Returns
    -------
    dict[str, Any]
        Summary of results.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Factor-Model Prior Integration")
    print("=" * 60)

    asset_prices, factor_prices = load_and_align_datasets()
    X_train, X_test, y_train, y_test = convert_and_split(
        asset_prices, factor_prices
    )
    factor_prior = build_factor_model_prior()
    model = build_model(factor_prior)
    population_train, population_test = fit_and_evaluate(
        model, X_train, X_test, y_train, y_test
    )

    plot_factor_model_frontier(
        population_train,
        population_test,
        RESULTS_DIR / "exp2_frontier_train_vs_test.png",
    )

    save_artifacts(
        asset_prices, factor_prices,
        X_train, X_test, y_train, y_test,
        model, population_train, population_test,
    )

    result = {
        "factor_model_fit_success": True,
        "n_frontier_portfolios": int(model.weights_.shape[0]),
        "n_factors": int(factor_prices.shape[1]),
        "ridge_alpha": RIDGE_ALPHA,
    }
    print(f"\n[Exp2] Factor model integration successful.")
    print("[Exp2] Experiment 2 complete.\n")
    return result


if __name__ == "__main__":
    run_experiment()
