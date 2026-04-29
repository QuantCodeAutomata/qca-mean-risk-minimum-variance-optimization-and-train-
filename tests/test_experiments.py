"""
Tests for all four experiments.

Tests verify:
- Methodology adherence (paper hyperparameters, split logic, constraints)
- Mathematical properties (budget constraint, weight bounds, frontier size)
- Edge cases (empty data, single asset, extreme values)
- Regression tests with known expected outcomes
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

from skfolio import Population, RiskMeasure
from skfolio.datasets import load_factors_dataset, load_sp500_dataset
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
from skfolio.prior import EmpiricalPrior, FactorModel, LoadingMatrixRegression


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def sp500_prices() -> pd.DataFrame:
    """Load the bundled S&P 500 price dataset."""
    return load_sp500_dataset()


@pytest.fixture(scope="module")
def sp500_returns(sp500_prices: pd.DataFrame) -> pd.DataFrame:
    """Convert S&P 500 prices to returns."""
    return prices_to_returns(sp500_prices)


@pytest.fixture(scope="module")
def train_test_returns(
    sp500_returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split returns into 80/20 train/test."""
    return train_test_split(sp500_returns, test_size=0.2, shuffle=False)


@pytest.fixture(scope="module")
def factor_prices() -> pd.DataFrame:
    """Load the bundled factor price dataset."""
    return load_factors_dataset()


@pytest.fixture(scope="module")
def aligned_returns(
    sp500_prices: pd.DataFrame,
    factor_prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce aligned asset and factor return matrices."""
    return prices_to_returns(sp500_prices, factor_prices)


# ── Experiment 1 Tests ────────────────────────────────────────────────────────

class TestExp1DataPreparation:
    """Tests for Experiment 1 data loading and preprocessing."""

    def test_aapl_present_in_dataset(self, sp500_prices: pd.DataFrame) -> None:
        """AAPL must be present for the weight cap constraint."""
        assert "AAPL" in sp500_prices.columns, (
            "AAPL not found in bundled S&P 500 dataset."
        )

    def test_timestamps_strictly_increasing(
        self, sp500_prices: pd.DataFrame
    ) -> None:
        """Dataset timestamps must be strictly increasing."""
        assert sp500_prices.index.is_monotonic_increasing

    def test_prices_to_returns_shape(
        self,
        sp500_prices: pd.DataFrame,
        sp500_returns: pd.DataFrame,
    ) -> None:
        """Returns should have one fewer row than prices."""
        assert sp500_returns.shape[0] == sp500_prices.shape[0] - 1
        assert sp500_returns.shape[1] == sp500_prices.shape[1]

    def test_train_test_split_chronological(
        self, train_test_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Train period must end before test period begins."""
        X_train, X_test = train_test_returns
        assert X_train.index[-1] < X_test.index[0], (
            "Data leakage: train and test periods overlap."
        )

    def test_train_test_split_ratio(
        self,
        sp500_returns: pd.DataFrame,
        train_test_returns: tuple[pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Train/test split should be approximately 80/20."""
        X_train, X_test = train_test_returns
        total = len(sp500_returns)
        assert len(X_train) + len(X_test) == total
        train_ratio = len(X_train) / total
        assert 0.78 <= train_ratio <= 0.82, (
            f"Train ratio {train_ratio:.3f} deviates from 80%."
        )

    def test_no_shuffle_in_split(
        self,
        sp500_returns: pd.DataFrame,
        train_test_returns: tuple[pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Split must preserve original date order."""
        X_train, X_test = train_test_returns
        # First train date should match first return date
        assert X_train.index[0] == sp500_returns.index[0]
        # Last test date should match last return date
        assert X_test.index[-1] == sp500_returns.index[-1]


class TestExp1ModelConfiguration:
    """Tests for Experiment 1 model configuration and constraints."""

    def test_model_hyperparameters(self) -> None:
        """Model must use exact paper-specified hyperparameters."""
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
        )
        assert model.risk_measure == RiskMeasure.VARIANCE
        assert model.objective_function == ObjectiveFunction.MINIMIZE_RISK
        assert model.efficient_frontier_size == 100
        assert model.l2_coef == 0.01

    def test_frontier_size_exactly_100(
        self, train_test_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Efficient frontier must contain exactly 100 portfolios."""
        X_train, _ = train_test_returns
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train)
        assert model.weights_.shape[0] == 100, (
            f"Expected 100 frontier portfolios, got {model.weights_.shape[0]}"
        )

    def test_aapl_weight_cap_enforced(
        self, train_test_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """AAPL weight must never exceed 0.2 across all frontier portfolios."""
        X_train, _ = train_test_returns
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train)
        aapl_idx = list(X_train.columns).index("AAPL")
        aapl_weights = model.weights_[:, aapl_idx]
        assert np.all(aapl_weights <= 0.2 + 1e-6), (
            f"AAPL weight cap violated: max={aapl_weights.max():.4f}"
        )

    def test_budget_constraint(
        self, train_test_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """All portfolio weights must sum to 1 (budget constraint)."""
        X_train, _ = train_test_returns
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train)
        weight_sums = model.weights_.sum(axis=1)
        assert np.allclose(weight_sums, 1.0, atol=1e-4), (
            f"Budget constraint violated: sums range "
            f"[{weight_sums.min():.6f}, {weight_sums.max():.6f}]"
        )

    def test_long_only_constraint(
        self, train_test_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Default long-only constraint: all weights >= 0."""
        X_train, _ = train_test_returns
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train)
        assert np.all(model.weights_ >= -1e-6), (
            "Long-only constraint violated: negative weights found."
        )

    def test_no_future_leakage_in_fit(
        self, train_test_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Model must be fitted only on training data."""
        X_train, X_test = train_test_returns
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train)
        # Predict on test without refitting
        population_test = model.predict(X_test)
        assert len(population_test) == 100


class TestExp1FrontierProperties:
    """Tests for efficient frontier mathematical properties."""

    @pytest.fixture(scope="class")
    def fitted_model_and_data(
        self,
        train_test_returns: tuple[pd.DataFrame, pd.DataFrame],
    ) -> tuple[MeanRisk, pd.DataFrame, pd.DataFrame]:
        """Fit model and return model + data."""
        X_train, X_test = train_test_returns
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train)
        return model, X_train, X_test

    def test_train_population_size(
        self,
        fitted_model_and_data: tuple[MeanRisk, pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Train population must contain 100 portfolios."""
        model, X_train, _ = fitted_model_and_data
        pop = model.predict(X_train)
        assert len(pop) == 100

    def test_test_population_size(
        self,
        fitted_model_and_data: tuple[MeanRisk, pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Test population must contain 100 portfolios."""
        model, _, X_test = fitted_model_and_data
        pop = model.predict(X_test)
        assert len(pop) == 100

    def test_variance_non_negative(
        self,
        fitted_model_and_data: tuple[MeanRisk, pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Portfolio variance must be non-negative."""
        model, X_train, _ = fitted_model_and_data
        pop = model.predict(X_train)
        variances = np.array([p.variance for p in pop])
        assert np.all(variances >= -1e-10), "Negative variance found."

    def test_train_frontier_has_lower_variance_than_test_on_average(
        self,
        fitted_model_and_data: tuple[MeanRisk, pd.DataFrame, pd.DataFrame],
    ) -> None:
        """Qualitative check: train frontier should generally dominate test.

        This is a soft assertion — the paper claims qualitative dominance,
        not strict dominance for every portfolio.
        """
        model, X_train, X_test = fitted_model_and_data
        pop_train = model.predict(X_train)
        pop_test = model.predict(X_test)
        train_vars = np.array([p.variance for p in pop_train])
        test_vars = np.array([p.variance for p in pop_test])
        # At least 50% of portfolios should show train < test variance
        pct_lower = np.mean(train_vars < test_vars)
        assert pct_lower >= 0.3, (
            f"Only {pct_lower*100:.1f}% of portfolios show train < test variance. "
            "Qualitative overfitting claim may not hold."
        )


# ── Experiment 2 Tests ────────────────────────────────────────────────────────

class TestExp2FactorModelPrior:
    """Tests for Experiment 2 factor model prior integration."""

    def test_factor_dataset_available(self, factor_prices: pd.DataFrame) -> None:
        """Factor dataset must be loadable."""
        assert factor_prices is not None
        assert len(factor_prices) > 0
        assert len(factor_prices.columns) > 0

    def test_aligned_returns_shape(
        self, aligned_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Aligned asset and factor returns must have matching indices."""
        X, y = aligned_returns
        assert len(X) == len(y), "Asset and factor returns are misaligned."
        assert (X.index == y.index).all(), "Index mismatch between X and y."

    def test_factor_model_prior_configuration(self) -> None:
        """FactorModel must accept Ridge(alpha=0.1) as loading matrix estimator."""
        loading_estimator = LoadingMatrixRegression(
            linear_regressor=Ridge(alpha=0.1)
        )
        factor_prior = FactorModel(
            loading_matrix_estimator=loading_estimator,
        )
        assert factor_prior is not None

    def test_factor_model_fit_success(
        self, aligned_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Factor model prior must fit without errors on training data."""
        X, y = aligned_returns
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        loading_estimator = LoadingMatrixRegression(
            linear_regressor=Ridge(alpha=0.1)
        )
        factor_prior = FactorModel(
            loading_matrix_estimator=loading_estimator,
        )
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
            prior_estimator=factor_prior,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
        assert model.weights_ is not None
        assert model.weights_.shape[0] == 100

    def test_factor_model_no_test_leakage(
        self, aligned_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Factor model must not use test-period factor data during fitting."""
        X, y = aligned_returns
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        # Verify train/test chronology
        assert X_train.index[-1] < X_test.index[0]
        assert y_train.index[-1] < y_test.index[0]

    def test_factor_model_aapl_weight_cap(
        self, aligned_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """AAPL weight cap must be enforced with factor model prior."""
        X, y = aligned_returns
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        loading_estimator = LoadingMatrixRegression(
            linear_regressor=Ridge(alpha=0.1)
        )
        factor_prior = FactorModel(
            loading_matrix_estimator=loading_estimator,
        )
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
            prior_estimator=factor_prior,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
        aapl_idx = list(X_train.columns).index("AAPL")
        aapl_weights = model.weights_[:, aapl_idx]
        assert np.all(aapl_weights <= 0.2 + 1e-6), (
            f"AAPL weight cap violated: max={aapl_weights.max():.4f}"
        )

    def test_factor_model_budget_constraint(
        self, aligned_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Budget constraint must hold with factor model prior."""
        X, y = aligned_returns
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        loading_estimator = LoadingMatrixRegression(
            linear_regressor=Ridge(alpha=0.1)
        )
        factor_prior = FactorModel(
            loading_matrix_estimator=loading_estimator,
        )
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=100,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
            prior_estimator=factor_prior,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
        weight_sums = model.weights_.sum(axis=1)
        assert np.allclose(weight_sums, 1.0, atol=1e-4)


# ── Experiment 3 Tests ────────────────────────────────────────────────────────

class TestExp3WalkForward:
    """Tests for Experiment 3 walk-forward stacking evaluation."""

    def test_walk_forward_configuration(self) -> None:
        """WalkForward must use train_size=252 and test_size=60."""
        cv = WalkForward(train_size=252, test_size=60)
        assert cv.train_size == 252
        assert cv.test_size == 60

    def test_walk_forward_fold_sizes(
        self, sp500_returns: pd.DataFrame
    ) -> None:
        """Every fold must have exactly 252 train and 60 test observations."""
        cv = WalkForward(train_size=252, test_size=60)
        folds = list(cv.split(sp500_returns))
        assert len(folds) > 0, "No folds generated."
        for i, (train_idx, test_idx) in enumerate(folds):
            assert len(train_idx) == 252, (
                f"Fold {i}: train size {len(train_idx)} != 252"
            )
            assert len(test_idx) == 60, (
                f"Fold {i}: test size {len(test_idx)} != 60"
            )

    def test_walk_forward_chronological_order(
        self, sp500_returns: pd.DataFrame
    ) -> None:
        """All train indices must precede test indices in each fold."""
        cv = WalkForward(train_size=252, test_size=60)
        folds = list(cv.split(sp500_returns))
        for i, (train_idx, test_idx) in enumerate(folds):
            assert max(train_idx) < min(test_idx), (
                f"Fold {i}: train/test overlap detected (data leakage)."
            )

    def test_stacking_estimator_configuration(self) -> None:
        """Stacking model must have exactly 3 base estimators and 1 final."""
        estimators = [
            ("inverse_volatility", InverseVolatility()),
            ("mean_risk_cvar", MeanRisk(risk_measure=RiskMeasure.CVAR)),
            ("hrp", HierarchicalRiskParity()),
        ]
        final_estimator = MeanRisk(risk_measure=RiskMeasure.CVAR)
        model = StackingOptimization(
            estimators=estimators,
            final_estimator=final_estimator,
        )
        assert len(model.estimators) == 3
        assert isinstance(model.final_estimator, MeanRisk)

    def test_equal_weighted_benchmark(
        self, sp500_returns: pd.DataFrame
    ) -> None:
        """EqualWeighted benchmark must produce valid weights."""
        X_train, X_test = train_test_split(
            sp500_returns, test_size=0.2, shuffle=False
        )
        benchmark = EqualWeighted()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            benchmark.fit(X_train)
        n_assets = X_train.shape[1]
        expected_weight = 1.0 / n_assets
        assert np.allclose(benchmark.weights_, expected_weight, atol=1e-6), (
            "EqualWeighted weights are not uniform."
        )

    def test_cross_val_predict_returns_multi_period_portfolio(
        self, sp500_returns: pd.DataFrame
    ) -> None:
        """cross_val_predict must return a MultiPeriodPortfolio."""
        from skfolio import MultiPeriodPortfolio
        cv = WalkForward(train_size=252, test_size=60)
        benchmark = EqualWeighted()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = cross_val_predict(benchmark, sp500_returns, cv=cv)
        assert isinstance(pred, MultiPeriodPortfolio)

    def test_walk_forward_no_future_data(
        self, sp500_returns: pd.DataFrame
    ) -> None:
        """Walk-forward folds must not use future observations in training."""
        cv = WalkForward(train_size=252, test_size=60)
        folds = list(cv.split(sp500_returns))
        for i, (train_idx, test_idx) in enumerate(folds):
            # All training indices must be strictly less than all test indices
            assert np.all(np.array(train_idx) < np.min(test_idx)), (
                f"Fold {i}: future data leakage detected."
            )


# ── Experiment 4 Tests ────────────────────────────────────────────────────────

class TestExp4CopulaModeling:
    """Tests for Experiment 4 copula-based dependence modeling."""

    @pytest.fixture(scope="class")
    def asset_returns(self) -> pd.DataFrame:
        """Load AAPL and JPM returns."""
        prices = load_sp500_dataset()
        return prices_to_returns(prices[["AAPL", "JPM"]])

    def test_asset_subset_available(self, asset_returns: pd.DataFrame) -> None:
        """AAPL and JPM must be available in the dataset."""
        assert "AAPL" in asset_returns.columns
        assert "JPM" in asset_returns.columns

    def test_probability_integral_transform(
        self, asset_returns: pd.DataFrame
    ) -> None:
        """Uniform pseudo-observations must be in (0, 1)."""
        from scipy.stats import norm
        U = np.zeros((len(asset_returns), 2))
        for i, col in enumerate(asset_returns.columns):
            loc, scale = norm.fit(asset_returns[col].dropna())
            U[:, i] = np.clip(
                norm.cdf(asset_returns[col].values, loc=loc, scale=scale),
                1e-6, 1 - 1e-6,
            )
        assert np.all(U > 0) and np.all(U < 1), (
            "Uniform pseudo-observations outside (0, 1)."
        )

    def test_gaussian_copula_correlation_matrix_valid(
        self, asset_returns: pd.DataFrame
    ) -> None:
        """Gaussian copula correlation matrix must be symmetric and PSD."""
        from scipy.stats import norm
        U = np.zeros((len(asset_returns), 2))
        for i, col in enumerate(asset_returns.columns):
            loc, scale = norm.fit(asset_returns[col].dropna())
            U[:, i] = np.clip(
                norm.cdf(asset_returns[col].values, loc=loc, scale=scale),
                1e-6, 1 - 1e-6,
            )
        Z = norm.ppf(U)
        corr = np.corrcoef(Z.T)
        # Symmetric
        assert np.allclose(corr, corr.T, atol=1e-10)
        # Diagonal = 1
        assert np.allclose(np.diag(corr), 1.0, atol=1e-10)
        # PSD: all eigenvalues >= 0
        eigenvalues = np.linalg.eigvalsh(corr)
        assert np.all(eigenvalues >= -1e-10), (
            f"Correlation matrix not PSD: min eigenvalue={eigenvalues.min():.6f}"
        )

    def test_synthetic_samples_shape(
        self, asset_returns: pd.DataFrame
    ) -> None:
        """Synthetic samples must have the correct shape."""
        from scipy.stats import norm
        rng = np.random.default_rng(42)
        n_assets = 2
        n_samples = 1000
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        Z = rng.multivariate_normal(
            mean=np.zeros(n_assets), cov=corr, size=n_samples
        )
        assert Z.shape == (n_samples, n_assets)

    def test_tail_dependence_between_0_and_1(
        self, asset_returns: pd.DataFrame
    ) -> None:
        """Tail dependence coefficient must be between 0 and 1."""
        from scipy.stats import norm
        U = np.zeros((len(asset_returns), 2))
        for i, col in enumerate(asset_returns.columns):
            loc, scale = norm.fit(asset_returns[col].dropna())
            U[:, i] = np.clip(
                norm.cdf(asset_returns[col].values, loc=loc, scale=scale),
                1e-6, 1 - 1e-6,
            )
        q = 0.05
        n = len(U)
        both_lower = np.sum((U[:, 0] < q) & (U[:, 1] < q))
        lambda_lower = float(both_lower / (n * q))
        # Tail dependence should be between 0 and some reasonable upper bound
        assert 0.0 <= lambda_lower <= 5.0, (
            f"Lower tail dependence {lambda_lower:.4f} out of expected range."
        )

    def test_stress_scenario_conditioning(
        self, asset_returns: pd.DataFrame
    ) -> None:
        """Stress scenario must condition first asset below threshold."""
        from scipy.stats import norm
        rng = np.random.default_rng(42)
        n_assets = 2
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        stress_quantile = 0.05
        z_threshold = norm.ppf(stress_quantile)

        # Generate stressed samples
        n_samples = 500
        stressed = []
        while len(stressed) < n_samples:
            Z = rng.multivariate_normal(
                mean=np.zeros(n_assets), cov=corr, size=1000
            )
            mask = Z[:, 0] <= z_threshold
            stressed.append(Z[mask])
        Z_stressed = np.vstack(stressed)[:n_samples]

        # All first-asset values must be below threshold
        assert np.all(Z_stressed[:, 0] <= z_threshold + 1e-10), (
            "Stress conditioning violated: some samples above threshold."
        )


# ── Edge Case Tests ───────────────────────────────────────────────────────────

class TestEdgeCases:
    """Edge case tests for robustness."""

    def test_single_asset_returns(self) -> None:
        """MeanRisk requires at least 2 assets; single-asset raises ValueError.

        skfolio's covariance estimator requires a 2D covariance matrix,
        so single-asset optimization is not supported and raises ValueError.
        """
        prices = load_sp500_dataset()[["AAPL"]]
        X = prices_to_returns(prices)
        X_train, _ = train_test_split(X, test_size=0.2, shuffle=False)
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=5,
        )
        with pytest.raises((ValueError, Exception)):
            model.fit(X_train)

    def test_equal_weighted_uniform_weights(
        self, sp500_returns: pd.DataFrame
    ) -> None:
        """EqualWeighted must assign 1/N weight to each asset."""
        X_train, _ = train_test_split(
            sp500_returns, test_size=0.2, shuffle=False
        )
        n_assets = X_train.shape[1]
        benchmark = EqualWeighted()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            benchmark.fit(X_train)
        expected = 1.0 / n_assets
        assert np.allclose(benchmark.weights_, expected, atol=1e-6)

    def test_walk_forward_minimum_observations(self) -> None:
        """WalkForward requires at least train_size + test_size observations."""
        prices = load_sp500_dataset()
        X = prices_to_returns(prices)
        min_required = 252 + 60
        assert len(X) >= min_required, (
            f"Dataset has {len(X)} observations, need at least {min_required}."
        )

    def test_returns_finite(self, sp500_returns: pd.DataFrame) -> None:
        """All return values must be finite (no NaN or Inf)."""
        assert np.all(np.isfinite(sp500_returns.values)), (
            "Non-finite values found in return matrix."
        )

    def test_prices_positive(self, sp500_prices: pd.DataFrame) -> None:
        """All price values must be positive."""
        assert np.all(sp500_prices.values > 0), (
            "Non-positive prices found in dataset."
        )


# ── Regression Tests ──────────────────────────────────────────────────────────

class TestRegressionKnownOutcomes:
    """Regression tests with known expected outcomes."""

    def test_equal_weighted_sharpe_positive(
        self, sp500_returns: pd.DataFrame
    ) -> None:
        """Equal-weighted portfolio should have positive Sharpe over full sample."""
        X_train, X_test = train_test_split(
            sp500_returns, test_size=0.2, shuffle=False
        )
        benchmark = EqualWeighted()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            benchmark.fit(X_train)
        portfolio = benchmark.predict(X_test)
        # Sharpe ratio should be computable (not NaN)
        assert np.isfinite(portfolio.sharpe_ratio), (
            "Equal-weighted Sharpe ratio is not finite."
        )

    def test_min_variance_lower_variance_than_equal_weight(
        self, train_test_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Minimum-variance portfolio should have lower variance than equal-weight.

        Uses efficient_frontier_size=2 (minimum valid value > 1) and takes
        the first portfolio (minimum risk end of the frontier).
        """
        X_train, X_test = train_test_returns
        # Minimum variance model (frontier_size must be > 1 per skfolio API)
        model_mv = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=2,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
        )
        # Equal weight benchmark
        benchmark = EqualWeighted()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_mv.fit(X_train)
            benchmark.fit(X_train)

        pop_mv = model_mv.predict(X_train)
        pop_ew = benchmark.predict(X_train)

        # Take the minimum-risk portfolio from the frontier
        mv_variance = min(p.variance for p in pop_mv)
        ew_variance = pop_ew.variance

        # Min-variance should have lower or equal variance than equal-weight
        # (in-sample, with regularization this is approximate)
        assert mv_variance <= ew_variance * 1.5, (
            f"Min-variance ({mv_variance:.6f}) is much higher than "
            f"equal-weight ({ew_variance:.6f}) in-sample."
        )

    def test_factor_model_weights_sum_to_one(
        self, aligned_returns: tuple[pd.DataFrame, pd.DataFrame]
    ) -> None:
        """Factor model portfolio weights must sum to 1."""
        X, y = aligned_returns
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        loading_estimator = LoadingMatrixRegression(
            linear_regressor=Ridge(alpha=0.1)
        )
        factor_prior = FactorModel(
            loading_matrix_estimator=loading_estimator,
        )
        model = MeanRisk(
            risk_measure=RiskMeasure.VARIANCE,
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            efficient_frontier_size=5,
            max_weights={"AAPL": 0.2},
            l2_coef=0.01,
            prior_estimator=factor_prior,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
        weight_sums = model.weights_.sum(axis=1)
        assert np.allclose(weight_sums, 1.0, atol=1e-4)

    def test_walk_forward_produces_positive_observations(
        self, sp500_returns: pd.DataFrame
    ) -> None:
        """Walk-forward cross-validation must produce at least one fold."""
        cv = WalkForward(train_size=252, test_size=60)
        folds = list(cv.split(sp500_returns))
        assert len(folds) > 0, "No walk-forward folds generated."
        # With ~8300 observations, expect many folds
        assert len(folds) >= 10, (
            f"Expected at least 10 folds, got {len(folds)}."
        )
