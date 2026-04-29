# Repository: qca-mean-risk-minimum-variance-optimization-and-train-

## Overview
Quantitative finance experiments reproducing mean-risk portfolio optimization
methodology using the skfolio library (version 0.6.0).

## Repository Structure
```
├── exp1_mean_risk_min_variance.py   # Exp1: MeanRisk min-variance + efficient frontier
├── exp2_factor_model_prior.py       # Exp2: FactorModel prior with Ridge regression
├── exp3_walk_forward_stacking.py    # Exp3: Walk-forward stacking vs equal weight
├── exp4_copula_synthetic_prior.py   # Exp4: Copula-based dependence modeling
├── run_all.py                       # Main runner: executes all experiments
├── tests/
│   └── test_experiments.py         # pytest tests for all experiments
├── results/                         # Output directory (plots, CSVs, JSON, RESULTS.md)
├── requirements.txt
└── AGENTS.md
```

## Key Library Notes (skfolio 0.6.0)

### Available APIs
- `skfolio.datasets.load_sp500_dataset()` — bundled S&P 500 prices (8313×20)
- `skfolio.datasets.load_factors_dataset()` — bundled factor prices (2264×5)
- `skfolio.preprocessing.prices_to_returns(prices)` — returns X
- `skfolio.preprocessing.prices_to_returns(prices, factors)` — returns (X, y)
- `skfolio.optimization.MeanRisk` — convex mean-risk optimizer
- `skfolio.optimization.ObjectiveFunction` — imported from `skfolio.optimization`
- `skfolio.optimization.InverseVolatility`, `EqualWeighted`, `HierarchicalRiskParity`
- `skfolio.optimization.StackingOptimization`
- `skfolio.prior.FactorModel`, `LoadingMatrixRegression`, `EmpiricalPrior`
- `skfolio.model_selection.WalkForward`, `cross_val_predict`
- `skfolio.Population`, `skfolio.RiskMeasure`

### NOT Available in 0.6.0
- `skfolio.prior.TimeSeriesFactorModel` — use `FactorModel` instead
- `skfolio.distribution.VineCopula` — not in this version
- `skfolio.prior.SyntheticData` — not in this version
- `skfolio.cluster.HierarchicalRiskParity` — use `skfolio.optimization.HierarchicalRiskParity`
- `skfolio.ObjectiveFunction` — use `skfolio.optimization.ObjectiveFunction`

### MeanRisk Key Parameters
- `max_weights`: accepts `float`, `dict[str, float]`, or array
  - Dict form: `{"AAPL": 0.2}` caps AAPL at 20%, others at default (1.0)
- `l2_coef`: L2 regularization coefficient
- `efficient_frontier_size`: number of frontier portfolios
- Default: long-only (min_weights=0, max_weights=1)

### FactorModel
- `loading_matrix_estimator`: accepts `LoadingMatrixRegression(linear_regressor=Ridge(alpha=0.1))`
- `factor_prior_estimator`: optional, defaults to EmpiricalPrior on factors

### WalkForward
- `train_size=252, test_size=60` for daily data
- Returns `MultiPeriodPortfolio` from `cross_val_predict`

## Paper Ambiguity
- Formulas use excess returns; examples use raw returns via `prices_to_returns()`
- Implementation follows examples literally (raw returns)

## Running Experiments
```bash
python run_all.py          # Run all experiments
pytest tests/ -v           # Run all tests
```

## Results
All outputs saved to `results/`:
- `RESULTS.md` — consolidated metrics and interpretation
- `exp{1-4}_metadata.json` — configuration and metadata
- `exp{1-4}_*.png` — visualization plots
- `exp{1-4}_*.csv` — data artifacts
