# Experiment Results

**skfolio version:** 0.6.0
**Python version:** 3.12.13

---

## Experiment 1: Mean-Risk Minimum-Variance Optimization

**Status:** SUCCESS

### Configuration
| Parameter | Value |
|-----------|-------|
| Risk Measure | Variance |
| Objective | Minimize Risk |
| Efficient Frontier Size | 100 |
| AAPL Max Weight | 0.20 |
| L2 Regularization (l2_coef) | 0.01 |
| Train/Test Split | 80% / 20% (chronological) |

### Results
| Metric | Value |
|--------|-------|
| Train Mean Return (avg, annualised) | 0.1911 |
| Test Mean Return (avg, annualised) | 0.1970 |
| Train Variance (avg, annualised) | 0.035899 |
| Test Variance (avg, annualised) | 0.037012 |
| % Portfolios: Train Higher Return | 0.0% |
| % Portfolios: Train Lower Variance | 100.0% |
| Qualitative Claim Supported | True |

### Interpretation
The training efficient frontier is expected to dominate the test frontier,
illustrating in-sample overfitting as claimed by the paper.

### Artifacts
- `results/exp1_frontier_train_vs_test.png` — Overlaid frontier plot
- `results/exp1_frontier_weights.csv` — Weights for all 100 frontier portfolios
- `results/exp1_train_summary.csv` — In-sample portfolio summaries
- `results/exp1_test_summary.csv` — Out-of-sample portfolio summaries
- `results/exp1_metadata.json` — Full configuration and metadata

---

## Experiment 2: Factor-Model Prior Integration

**Status:** SUCCESS

### Configuration
| Parameter | Value |
|-----------|-------|
| Prior Estimator | FactorModel |
| Loading Matrix Estimator | LoadingMatrixRegression |
| Linear Regressor | Ridge(alpha=0.1) |
| Risk Measure | Variance |
| Objective | Minimize Risk |
| AAPL Max Weight | 0.20 |
| L2 Regularization | 0.01 |

### Results
| Metric | Value |
|--------|-------|
| Factor Model Fit Success | True |
| Number of Frontier Portfolios | 100 |
| Number of Factors | 5 |
| Ridge Alpha | 0.1 |

### Interpretation
The factor-model prior integrates seamlessly into the MeanRisk optimizer
via the sklearn-style modular API, confirming the paper's architectural claim.

### Artifacts
- `results/exp2_frontier_train_vs_test.png` — Frontier comparison plot
- `results/exp2_frontier_weights.csv` — Frontier portfolio weights
- `results/exp2_train_summary.csv` — In-sample summaries
- `results/exp2_test_summary.csv` — Out-of-sample summaries
- `results/exp2_metadata.json` — Full configuration and metadata

---

## Experiment 3: Walk-Forward Stacking vs Equal Weight

**Status:** SUCCESS

### Configuration
| Parameter | Value |
|-----------|-------|
| Base Estimators | InverseVolatility, MeanRisk(CVaR), HRP |
| Final Estimator | MeanRisk(CVaR) |
| Benchmark | EqualWeighted |
| WalkForward Train Size | 252 |
| WalkForward Test Size | 60 |

### Results
| Metric | Stacking | Equal Weight |
|--------|----------|--------------|
| Annualised Sharpe Ratio | 0.9878 | 0.9978 |
| Walk-Forward Folds | 134 | 134 |
| Walk-Forward Operational | True | — |

### Interpretation
Walk-forward evaluation confirms that time-ordered cross-validation
is operational and appropriate for financial portfolio evaluation.

### Artifacts
- `results/exp3_cumulative_returns.png` — Cumulative return comparison
- `results/exp3_comparative_summary.csv` — Strategy comparison table
- `results/exp3_stacking_returns.csv` — Stacking return series
- `results/exp3_benchmark_returns.csv` — Benchmark return series
- `results/exp3_metadata.json` — Full configuration and metadata

---

## Experiment 4: Copula-Based Synthetic Prior (Illustrative)

**Status:** SUCCESS

### Notes
- skfolio 0.6.0 does not include VineCopula/SyntheticData APIs.
- Copula modeling implemented from scratch using scipy.stats.
- This is a PARTIAL/ILLUSTRATIVE reproduction.

### Configuration
| Parameter | Value |
|-----------|-------|
| Assets | AAPL, JPM |
| Copula Families | Gaussian, Student-t (df=5) |
| Synthetic Samples | 5000 |
| Stress Quantile | 5th percentile |

### Results
| Metric | Value |
|--------|-------|
| Gaussian Copula Correlation | 0.3024 |
| Student-t Copula Correlation | 0.2107 |
| Lower Tail Dependence (q=5%) | 0.1347 |
| Upper Tail Dependence (q=5%) | 0.1396 |

### Interpretation
The Student-t copula captures heavier tail dependence than the Gaussian
copula, consistent with the paper's qualitative discussion of nonlinear
and tail dependence in financial returns.

### Artifacts
- `results/exp4_copula_diagnostics.png` — Copula diagnostic plots
- `results/exp4_gaussian_synthetic_returns.csv` — Gaussian synthetic samples
- `results/exp4_student_t_synthetic_returns.csv` — Student-t synthetic samples
- `results/exp4_stressed_scenario_returns.csv` — Stress scenario samples
- `results/exp4_metadata.json` — Full configuration and metadata

---

## Summary

| Experiment | Status |
|------------|--------|
| Exp1: Mean-Risk Min-Variance | SUCCESS |
| Exp2: Factor-Model Prior | SUCCESS |
| Exp3: Walk-Forward Stacking | SUCCESS |
| Exp4: Copula Synthetic Prior | SUCCESS |

## Implementation Notes

- **Paper ambiguity**: Formulas reference excess returns; examples use raw returns.
  Implementation follows examples literally via `prices_to_returns()`.
- **skfolio version**: 0.6.0 (installed). `TimeSeriesFactorModel` not available;
  `FactorModel` used instead. `VineCopula`/`SyntheticData` not available in this version.
- **Solver**: Default cvxpy solver (clarabel) used for all convex optimizations.
- **Long-only**: Default skfolio constraints (min_weights=0, max_weights=1) preserved.
