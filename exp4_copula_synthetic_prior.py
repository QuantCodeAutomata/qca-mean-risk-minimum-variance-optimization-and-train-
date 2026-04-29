"""
Experiment 4: Copula-Based Synthetic Prior and Stress-Testing Illustration.

Optional partial reproduction of the paper's copula-based illustration.
This experiment uses scipy.stats Gaussian and Student-t copulas to model
nonlinear and tail dependence between asset returns, as the skfolio 0.6.0
version does not include the VineCopula/SyntheticData distribution module
present in later versions.

Classification: PARTIAL / ILLUSTRATIVE — skfolio 0.6.0 does not expose
VineCopula or SyntheticData APIs. This experiment implements copula-based
dependence modeling from scratch using scipy.stats, which is the closest
available equivalent for the paper's qualitative illustration.

Custom copula implementation — Context7 found no library equivalent in
skfolio 0.6.0 (VineCopula/SyntheticData not available in this version).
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
from scipy import stats
from scipy.stats import norm, t as t_dist
from sklearn.model_selection import train_test_split

from skfolio.datasets import load_sp500_dataset
from skfolio.preprocessing import prices_to_returns

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ── Experiment configuration ──────────────────────────────────────────────────
ASSET_SUBSET = ["AAPL", "JPM"]   # Paper mentions these as plausible candidates
N_SYNTHETIC_SAMPLES = 5000
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Stress scenario: simulate a market shock (negative tail conditioning)
STRESS_QUANTILE = 0.05  # 5th percentile shock on first asset


def load_asset_subset(
    asset_names: list[str],
) -> pd.DataFrame:
    """Load the bundled S&P 500 dataset and extract the asset subset.

    Parameters
    ----------
    asset_names : list[str]
        Asset names to extract.

    Returns
    -------
    pd.DataFrame
        Return matrix for the selected assets.

    Raises
    ------
    ValueError
        If any requested asset is not in the dataset.
    """
    prices = load_sp500_dataset()
    missing = [a for a in asset_names if a not in prices.columns]
    if missing:
        raise ValueError(f"Assets not found in dataset: {missing}")

    X = prices_to_returns(prices[asset_names])
    print(f"[Exp4] Asset subset: {asset_names}")
    print(f"[Exp4] Returns shape: {X.shape}")
    print(f"[Exp4] Date range: {X.index[0].date()} to {X.index[-1].date()}")
    return X


def fit_marginals(X: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Fit normal marginal distributions to each asset's returns.

    Parameters
    ----------
    X : pd.DataFrame
        Asset return matrix.

    Returns
    -------
    dict[str, dict[str, float]]
        Fitted marginal parameters {asset: {loc, scale}}.
    """
    marginals = {}
    for col in X.columns:
        loc, scale = norm.fit(X[col].dropna())
        marginals[col] = {"loc": float(loc), "scale": float(scale)}
        print(f"[Exp4] Marginal {col}: loc={loc:.6f}, scale={scale:.6f}")
    return marginals


def returns_to_uniform(
    X: pd.DataFrame,
    marginals: dict[str, dict[str, float]],
) -> np.ndarray:
    """Transform returns to uniform marginals via probability integral transform.

    Parameters
    ----------
    X : pd.DataFrame
        Asset return matrix.
    marginals : dict[str, dict[str, float]]
        Fitted marginal parameters.

    Returns
    -------
    np.ndarray
        Uniform pseudo-observations of shape (n_obs, n_assets).
    """
    U = np.zeros((len(X), len(X.columns)))
    for i, col in enumerate(X.columns):
        params = marginals[col]
        # Clip to avoid exact 0 or 1 (numerical stability)
        U[:, i] = np.clip(
            norm.cdf(X[col].values, loc=params["loc"], scale=params["scale"]),
            1e-6, 1 - 1e-6,
        )
    return U


def fit_gaussian_copula(U: np.ndarray) -> np.ndarray:
    """Fit a Gaussian copula to uniform pseudo-observations.

    Estimates the linear correlation matrix of the normal scores.

    Parameters
    ----------
    U : np.ndarray
        Uniform pseudo-observations of shape (n_obs, n_assets).

    Returns
    -------
    np.ndarray
        Estimated correlation matrix of shape (n_assets, n_assets).
    """
    # Transform uniform to normal scores
    Z = norm.ppf(U)
    # Estimate correlation matrix
    corr_matrix = np.corrcoef(Z.T)
    print(f"[Exp4] Gaussian copula correlation matrix:\n{corr_matrix}")
    return corr_matrix


def fit_student_t_copula(
    U: np.ndarray,
    df_init: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Fit a Student-t copula to uniform pseudo-observations.

    Uses a fixed degrees-of-freedom parameter and estimates the
    correlation matrix from t-scores.

    Parameters
    ----------
    U : np.ndarray
        Uniform pseudo-observations of shape (n_obs, n_assets).
    df_init : float
        Degrees of freedom for the Student-t copula.

    Returns
    -------
    tuple[np.ndarray, float]
        (correlation_matrix, degrees_of_freedom)
    """
    # Transform uniform to t-scores
    T = t_dist.ppf(U, df=df_init)
    # Estimate correlation matrix from t-scores
    corr_matrix = np.corrcoef(T.T)
    print(f"[Exp4] Student-t copula (df={df_init}) correlation matrix:\n"
          f"{corr_matrix}")
    return corr_matrix, df_init


def sample_gaussian_copula(
    corr_matrix: np.ndarray,
    marginals: dict[str, dict[str, float]],
    n_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample synthetic returns from a Gaussian copula.

    Parameters
    ----------
    corr_matrix : np.ndarray
        Copula correlation matrix.
    marginals : dict[str, dict[str, float]]
        Marginal distribution parameters.
    n_samples : int
        Number of synthetic samples to generate.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    pd.DataFrame
        Synthetic return samples of shape (n_samples, n_assets).
    """
    asset_names = list(marginals.keys())
    n_assets = len(asset_names)

    # Sample from multivariate normal with the copula correlation
    Z = rng.multivariate_normal(
        mean=np.zeros(n_assets),
        cov=corr_matrix,
        size=n_samples,
    )
    # Transform to uniform via normal CDF
    U_synth = norm.cdf(Z)
    # Transform to returns via inverse marginal CDF
    X_synth = np.zeros_like(U_synth)
    for i, col in enumerate(asset_names):
        params = marginals[col]
        X_synth[:, i] = norm.ppf(
            U_synth[:, i], loc=params["loc"], scale=params["scale"]
        )

    return pd.DataFrame(X_synth, columns=asset_names)


def sample_student_t_copula(
    corr_matrix: np.ndarray,
    df: float,
    marginals: dict[str, dict[str, float]],
    n_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample synthetic returns from a Student-t copula.

    Parameters
    ----------
    corr_matrix : np.ndarray
        Copula correlation matrix.
    df : float
        Degrees of freedom.
    marginals : dict[str, dict[str, float]]
        Marginal distribution parameters.
    n_samples : int
        Number of synthetic samples to generate.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    pd.DataFrame
        Synthetic return samples of shape (n_samples, n_assets).
    """
    asset_names = list(marginals.keys())
    n_assets = len(asset_names)

    # Sample from multivariate t distribution
    # Using Cholesky decomposition: t = Z / sqrt(chi2/df)
    Z = rng.multivariate_normal(
        mean=np.zeros(n_assets),
        cov=corr_matrix,
        size=n_samples,
    )
    chi2_samples = rng.chisquare(df=df, size=n_samples)
    T = Z / np.sqrt(chi2_samples[:, None] / df)

    # Transform to uniform via t CDF
    U_synth = t_dist.cdf(T, df=df)
    # Transform to returns via inverse marginal CDF
    X_synth = np.zeros_like(U_synth)
    for i, col in enumerate(asset_names):
        params = marginals[col]
        X_synth[:, i] = norm.ppf(
            np.clip(U_synth[:, i], 1e-6, 1 - 1e-6),
            loc=params["loc"],
            scale=params["scale"],
        )

    return pd.DataFrame(X_synth, columns=asset_names)


def generate_stress_scenario(
    X_historical: pd.DataFrame,
    corr_matrix: np.ndarray,
    marginals: dict[str, dict[str, float]],
    stress_quantile: float,
    n_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate a stress scenario by conditioning on a tail event.

    Conditions the first asset on a negative tail shock (below stress_quantile)
    and samples the remaining assets from the conditional Gaussian copula.

    Parameters
    ----------
    X_historical : pd.DataFrame
        Historical return matrix.
    corr_matrix : np.ndarray
        Gaussian copula correlation matrix.
    marginals : dict[str, dict[str, float]]
        Marginal distribution parameters.
    stress_quantile : float
        Quantile threshold for the stress event on the first asset.
    n_samples : int
        Number of stressed samples to generate.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    pd.DataFrame
        Stressed synthetic return samples.
    """
    asset_names = list(marginals.keys())
    n_assets = len(asset_names)

    # Threshold in normal score space
    z_threshold = norm.ppf(stress_quantile)

    # Sample from multivariate normal and keep only stressed scenarios
    stressed_samples = []
    batch_size = n_samples * 20  # oversample to get enough stressed scenarios

    while len(stressed_samples) < n_samples:
        Z = rng.multivariate_normal(
            mean=np.zeros(n_assets),
            cov=corr_matrix,
            size=batch_size,
        )
        # Keep only samples where first asset is below threshold
        mask = Z[:, 0] <= z_threshold
        stressed_samples.append(Z[mask])
        if len(stressed_samples) > 0:
            combined = np.vstack(stressed_samples)
            if len(combined) >= n_samples:
                stressed_samples = [combined[:n_samples]]
                break

    Z_stressed = np.vstack(stressed_samples)[:n_samples]

    # Transform to returns
    U_stressed = norm.cdf(Z_stressed)
    X_stressed = np.zeros_like(U_stressed)
    for i, col in enumerate(asset_names):
        params = marginals[col]
        X_stressed[:, i] = norm.ppf(
            np.clip(U_stressed[:, i], 1e-6, 1 - 1e-6),
            loc=params["loc"],
            scale=params["scale"],
        )

    print(f"[Exp4] Stress scenario: {n_samples} samples with "
          f"{asset_names[0]} <= {stress_quantile*100:.0f}th percentile")
    return pd.DataFrame(X_stressed, columns=asset_names)


def compute_tail_dependence(
    U: np.ndarray,
    quantile: float = 0.05,
) -> dict[str, float]:
    """Compute empirical lower tail dependence coefficient.

    The lower tail dependence coefficient lambda_L measures the probability
    that both assets are in their lower tail simultaneously:
    lambda_L = P(U1 < q | U2 < q) as q -> 0.

    Parameters
    ----------
    U : np.ndarray
        Uniform pseudo-observations of shape (n_obs, 2).
    quantile : float
        Tail quantile threshold.

    Returns
    -------
    dict[str, float]
        Empirical tail dependence statistics.
    """
    assert U.shape[1] == 2, "Tail dependence requires exactly 2 assets."
    n = len(U)
    q = quantile

    # Lower tail dependence: P(U1 < q, U2 < q) / q
    both_lower = np.sum((U[:, 0] < q) & (U[:, 1] < q))
    lambda_lower = float(both_lower / (n * q))

    # Upper tail dependence: P(U1 > 1-q, U2 > 1-q) / q
    both_upper = np.sum((U[:, 0] > 1 - q) & (U[:, 1] > 1 - q))
    lambda_upper = float(both_upper / (n * q))

    return {
        "lower_tail_dependence": lambda_lower,
        "upper_tail_dependence": lambda_upper,
        "tail_quantile": q,
    }


def plot_copula_diagnostics(
    X: pd.DataFrame,
    U: np.ndarray,
    X_gaussian_synth: pd.DataFrame,
    X_t_synth: pd.DataFrame,
    X_stressed: pd.DataFrame,
    save_path: Path,
) -> None:
    """Plot copula diagnostics: scatter plots and dependence visualization.

    Parameters
    ----------
    X : pd.DataFrame
        Historical returns.
    U : np.ndarray
        Uniform pseudo-observations.
    X_gaussian_synth : pd.DataFrame
        Gaussian copula synthetic samples.
    X_t_synth : pd.DataFrame
        Student-t copula synthetic samples.
    X_stressed : pd.DataFrame
        Stressed scenario samples.
    save_path : Path
        File path to save the figure.
    """
    asset_names = list(X.columns)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. Historical returns scatter
    axes[0, 0].scatter(X.iloc[:, 0], X.iloc[:, 1], alpha=0.3, s=5,
                       color="steelblue")
    axes[0, 0].set_title(f"Historical Returns\n{asset_names[0]} vs "
                         f"{asset_names[1]}", fontsize=10)
    axes[0, 0].set_xlabel(asset_names[0])
    axes[0, 0].set_ylabel(asset_names[1])

    # 2. Uniform pseudo-observations (copula data)
    axes[0, 1].scatter(U[:, 0], U[:, 1], alpha=0.3, s=5, color="purple")
    axes[0, 1].set_title("Copula Pseudo-Observations\n(Uniform Marginals)",
                         fontsize=10)
    axes[0, 1].set_xlabel(f"U({asset_names[0]})")
    axes[0, 1].set_ylabel(f"U({asset_names[1]})")

    # 3. Gaussian copula synthetic samples
    axes[0, 2].scatter(X_gaussian_synth.iloc[:, 0], X_gaussian_synth.iloc[:, 1],
                       alpha=0.2, s=3, color="green")
    axes[0, 2].set_title(f"Gaussian Copula Synthetic\n(n={len(X_gaussian_synth)})",
                         fontsize=10)
    axes[0, 2].set_xlabel(asset_names[0])
    axes[0, 2].set_ylabel(asset_names[1])

    # 4. Student-t copula synthetic samples
    axes[1, 0].scatter(X_t_synth.iloc[:, 0], X_t_synth.iloc[:, 1],
                       alpha=0.2, s=3, color="orange")
    axes[1, 0].set_title(f"Student-t Copula Synthetic\n(n={len(X_t_synth)})",
                         fontsize=10)
    axes[1, 0].set_xlabel(asset_names[0])
    axes[1, 0].set_ylabel(asset_names[1])

    # 5. Stressed scenario
    axes[1, 1].scatter(X_stressed.iloc[:, 0], X_stressed.iloc[:, 1],
                       alpha=0.3, s=5, color="red")
    axes[1, 1].set_title(
        f"Stress Scenario\n({asset_names[0]} <= {STRESS_QUANTILE*100:.0f}th pct)",
        fontsize=10,
    )
    axes[1, 1].set_xlabel(asset_names[0])
    axes[1, 1].set_ylabel(asset_names[1])

    # 6. Return distribution comparison
    axes[1, 2].hist(X.iloc[:, 0], bins=50, alpha=0.5, label="Historical",
                    color="steelblue", density=True)
    axes[1, 2].hist(X_gaussian_synth.iloc[:, 0], bins=50, alpha=0.5,
                    label="Gaussian Copula", color="green", density=True)
    axes[1, 2].hist(X_t_synth.iloc[:, 0], bins=50, alpha=0.5,
                    label="Student-t Copula", color="orange", density=True)
    axes[1, 2].set_title(f"{asset_names[0]} Return Distribution", fontsize=10)
    axes[1, 2].set_xlabel("Return")
    axes[1, 2].legend(fontsize=8)

    plt.suptitle(
        f"Exp4: Copula-Based Dependence Modeling\n"
        f"Assets: {', '.join(asset_names)} (Illustrative)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Exp4] Copula diagnostics plot saved to {save_path}")


def save_artifacts(
    X: pd.DataFrame,
    marginals: dict[str, dict[str, float]],
    gaussian_corr: np.ndarray,
    t_corr: np.ndarray,
    t_df: float,
    tail_dep: dict[str, float],
    X_gaussian_synth: pd.DataFrame,
    X_t_synth: pd.DataFrame,
    X_stressed: pd.DataFrame,
) -> None:
    """Save all experiment artifacts.

    Parameters
    ----------
    X : pd.DataFrame
        Historical return matrix.
    marginals : dict
        Fitted marginal parameters.
    gaussian_corr : np.ndarray
        Gaussian copula correlation matrix.
    t_corr : np.ndarray
        Student-t copula correlation matrix.
    t_df : float
        Student-t degrees of freedom.
    tail_dep : dict
        Tail dependence statistics.
    X_gaussian_synth : pd.DataFrame
        Gaussian copula synthetic samples.
    X_t_synth : pd.DataFrame
        Student-t copula synthetic samples.
    X_stressed : pd.DataFrame
        Stressed scenario samples.
    """
    metadata = {
        "skfolio_version": "0.6.0",
        "experiment_status": "PARTIAL/ILLUSTRATIVE",
        "reason": (
            "skfolio 0.6.0 does not include VineCopula/SyntheticData. "
            "Copula modeling implemented from scratch using scipy.stats."
        ),
        "asset_subset": list(X.columns),
        "n_historical_observations": int(len(X)),
        "date_range": {
            "start": str(X.index[0].date()),
            "end": str(X.index[-1].date()),
        },
        "marginals": marginals,
        "gaussian_copula": {
            "correlation_matrix": gaussian_corr.tolist(),
        },
        "student_t_copula": {
            "correlation_matrix": t_corr.tolist(),
            "degrees_of_freedom": t_df,
        },
        "tail_dependence": tail_dep,
        "n_synthetic_samples": N_SYNTHETIC_SAMPLES,
        "stress_quantile": STRESS_QUANTILE,
    }

    with open(RESULTS_DIR / "exp4_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    X_gaussian_synth.to_csv(
        RESULTS_DIR / "exp4_gaussian_synthetic_returns.csv", index=False
    )
    X_t_synth.to_csv(
        RESULTS_DIR / "exp4_student_t_synthetic_returns.csv", index=False
    )
    X_stressed.to_csv(
        RESULTS_DIR / "exp4_stressed_scenario_returns.csv", index=False
    )
    print(f"[Exp4] Artifacts saved to {RESULTS_DIR}/")


def run_experiment() -> dict[str, Any]:
    """Run the full Experiment 4 pipeline.

    Returns
    -------
    dict[str, Any]
        Summary of results.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Copula-Based Synthetic Prior (Illustrative)")
    print("=" * 60)
    print("[Exp4] NOTE: skfolio 0.6.0 does not include VineCopula/SyntheticData.")
    print("[Exp4] Using scipy.stats-based copula implementation (custom).")

    rng = np.random.default_rng(RANDOM_STATE)

    X = load_asset_subset(ASSET_SUBSET)

    # Fit marginal distributions
    marginals = fit_marginals(X)

    # Transform to uniform pseudo-observations
    U = returns_to_uniform(X, marginals)

    # Fit Gaussian copula
    gaussian_corr = fit_gaussian_copula(U)

    # Fit Student-t copula (df=5 for heavier tails)
    t_corr, t_df = fit_student_t_copula(U, df_init=5.0)

    # Compute empirical tail dependence
    tail_dep = compute_tail_dependence(U, quantile=STRESS_QUANTILE)
    print(f"[Exp4] Tail dependence (q={STRESS_QUANTILE}):")
    for k, v in tail_dep.items():
        print(f"  {k}: {v:.4f}")

    # Generate synthetic samples
    X_gaussian_synth = sample_gaussian_copula(
        gaussian_corr, marginals, N_SYNTHETIC_SAMPLES, rng
    )
    X_t_synth = sample_student_t_copula(
        t_corr, t_df, marginals, N_SYNTHETIC_SAMPLES, rng
    )

    # Generate stress scenario
    X_stressed = generate_stress_scenario(
        X, gaussian_corr, marginals, STRESS_QUANTILE, N_SYNTHETIC_SAMPLES, rng
    )

    # Plot diagnostics
    plot_copula_diagnostics(
        X, U, X_gaussian_synth, X_t_synth, X_stressed,
        RESULTS_DIR / "exp4_copula_diagnostics.png",
    )

    save_artifacts(
        X, marginals, gaussian_corr, t_corr, t_df,
        tail_dep, X_gaussian_synth, X_t_synth, X_stressed,
    )

    result = {
        "experiment_status": "PARTIAL/ILLUSTRATIVE",
        "assets": ASSET_SUBSET,
        "gaussian_correlation": float(gaussian_corr[0, 1]),
        "student_t_correlation": float(t_corr[0, 1]),
        "lower_tail_dependence": tail_dep["lower_tail_dependence"],
        "upper_tail_dependence": tail_dep["upper_tail_dependence"],
        "n_synthetic_samples": N_SYNTHETIC_SAMPLES,
    }
    print(f"\n[Exp4] Gaussian copula correlation: "
          f"{result['gaussian_correlation']:.4f}")
    print(f"[Exp4] Student-t copula correlation: "
          f"{result['student_t_correlation']:.4f}")
    print(f"[Exp4] Lower tail dependence: "
          f"{result['lower_tail_dependence']:.4f}")
    print("[Exp4] Experiment 4 complete.\n")
    return result


if __name__ == "__main__":
    run_experiment()
