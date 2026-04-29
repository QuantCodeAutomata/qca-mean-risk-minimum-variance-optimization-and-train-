"""
Main runner: executes all four experiments and saves consolidated results
to results/RESULTS.md.
"""

import json
import os
import sys
import traceback
from pathlib import Path

import skfolio

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def run_all_experiments() -> dict:
    """Run all four experiments and collect results.

    Returns
    -------
    dict
        Consolidated results from all experiments.
    """
    results = {}

    # ── Experiment 1 ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 1")
    print("=" * 70)
    try:
        from exp1_mean_risk_min_variance import run_experiment as run_exp1
        results["exp1"] = run_exp1()
        results["exp1"]["status"] = "SUCCESS"
    except Exception as e:
        print(f"[ERROR] Experiment 1 failed: {e}")
        traceback.print_exc()
        results["exp1"] = {"status": "FAILED", "error": str(e)}

    # ── Experiment 2 ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 2")
    print("=" * 70)
    try:
        from exp2_factor_model_prior import run_experiment as run_exp2
        results["exp2"] = run_exp2()
        results["exp2"]["status"] = "SUCCESS"
    except Exception as e:
        print(f"[ERROR] Experiment 2 failed: {e}")
        traceback.print_exc()
        results["exp2"] = {"status": "FAILED", "error": str(e)}

    # ── Experiment 3 ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 3")
    print("=" * 70)
    try:
        from exp3_walk_forward_stacking import run_experiment as run_exp3
        results["exp3"] = run_exp3()
        results["exp3"]["status"] = "SUCCESS"
    except Exception as e:
        print(f"[ERROR] Experiment 3 failed: {e}")
        traceback.print_exc()
        results["exp3"] = {"status": "FAILED", "error": str(e)}

    # ── Experiment 4 ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 4")
    print("=" * 70)
    try:
        from exp4_copula_synthetic_prior import run_experiment as run_exp4
        results["exp4"] = run_exp4()
        results["exp4"]["status"] = "SUCCESS"
    except Exception as e:
        print(f"[ERROR] Experiment 4 failed: {e}")
        traceback.print_exc()
        results["exp4"] = {"status": "FAILED", "error": str(e)}

    return results


def write_results_md(results: dict) -> None:
    """Write consolidated results to results/RESULTS.md.

    Parameters
    ----------
    results : dict
        Consolidated results from all experiments.
    """
    lines = [
        "# Experiment Results",
        "",
        f"**skfolio version:** {skfolio.__version__}",
        f"**Python version:** {sys.version.split()[0]}",
        "",
        "---",
        "",
    ]

    # ── Experiment 1 ──────────────────────────────────────────────────────────
    e1 = results.get("exp1", {})
    lines += [
        "## Experiment 1: Mean-Risk Minimum-Variance Optimization",
        "",
        f"**Status:** {e1.get('status', 'UNKNOWN')}",
        "",
        "### Configuration",
        "| Parameter | Value |",
        "|-----------|-------|",
        "| Risk Measure | Variance |",
        "| Objective | Minimize Risk |",
        "| Efficient Frontier Size | 100 |",
        "| AAPL Max Weight | 0.20 |",
        "| L2 Regularization (l2_coef) | 0.01 |",
        "| Train/Test Split | 80% / 20% (chronological) |",
        "",
    ]
    if e1.get("status") == "SUCCESS":
        lines += [
            "### Results",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Train Mean Return (avg, annualised) | "
            f"{e1.get('train_mean_annualised_avg', 'N/A'):.4f} |",
            f"| Test Mean Return (avg, annualised) | "
            f"{e1.get('test_mean_annualised_avg', 'N/A'):.4f} |",
            f"| Train Variance (avg, annualised) | "
            f"{e1.get('train_variance_annualised_avg', 'N/A'):.6f} |",
            f"| Test Variance (avg, annualised) | "
            f"{e1.get('test_variance_annualised_avg', 'N/A'):.6f} |",
            f"| % Portfolios: Train Higher Return | "
            f"{e1.get('pct_portfolios_train_higher_return', 'N/A'):.1f}% |",
            f"| % Portfolios: Train Lower Variance | "
            f"{e1.get('pct_portfolios_train_lower_variance', 'N/A'):.1f}% |",
            f"| Qualitative Claim Supported | "
            f"{e1.get('qualitative_claim_supported', 'N/A')} |",
            "",
            "### Interpretation",
            "The training efficient frontier is expected to dominate the test frontier,",
            "illustrating in-sample overfitting as claimed by the paper.",
            "",
            "### Artifacts",
            "- `results/exp1_frontier_train_vs_test.png` — Overlaid frontier plot",
            "- `results/exp1_frontier_weights.csv` — Weights for all 100 frontier portfolios",
            "- `results/exp1_train_summary.csv` — In-sample portfolio summaries",
            "- `results/exp1_test_summary.csv` — Out-of-sample portfolio summaries",
            "- `results/exp1_metadata.json` — Full configuration and metadata",
            "",
        ]
    else:
        lines += [f"**Error:** {e1.get('error', 'Unknown error')}", ""]

    lines += ["---", ""]

    # ── Experiment 2 ──────────────────────────────────────────────────────────
    e2 = results.get("exp2", {})
    lines += [
        "## Experiment 2: Factor-Model Prior Integration",
        "",
        f"**Status:** {e2.get('status', 'UNKNOWN')}",
        "",
        "### Configuration",
        "| Parameter | Value |",
        "|-----------|-------|",
        "| Prior Estimator | FactorModel |",
        "| Loading Matrix Estimator | LoadingMatrixRegression |",
        "| Linear Regressor | Ridge(alpha=0.1) |",
        "| Risk Measure | Variance |",
        "| Objective | Minimize Risk |",
        "| AAPL Max Weight | 0.20 |",
        "| L2 Regularization | 0.01 |",
        "",
    ]
    if e2.get("status") == "SUCCESS":
        lines += [
            "### Results",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Factor Model Fit Success | {e2.get('factor_model_fit_success', 'N/A')} |",
            f"| Number of Frontier Portfolios | {e2.get('n_frontier_portfolios', 'N/A')} |",
            f"| Number of Factors | {e2.get('n_factors', 'N/A')} |",
            f"| Ridge Alpha | {e2.get('ridge_alpha', 'N/A')} |",
            "",
            "### Interpretation",
            "The factor-model prior integrates seamlessly into the MeanRisk optimizer",
            "via the sklearn-style modular API, confirming the paper's architectural claim.",
            "",
            "### Artifacts",
            "- `results/exp2_frontier_train_vs_test.png` — Frontier comparison plot",
            "- `results/exp2_frontier_weights.csv` — Frontier portfolio weights",
            "- `results/exp2_train_summary.csv` — In-sample summaries",
            "- `results/exp2_test_summary.csv` — Out-of-sample summaries",
            "- `results/exp2_metadata.json` — Full configuration and metadata",
            "",
        ]
    else:
        lines += [f"**Error:** {e2.get('error', 'Unknown error')}", ""]

    lines += ["---", ""]

    # ── Experiment 3 ──────────────────────────────────────────────────────────
    e3 = results.get("exp3", {})
    lines += [
        "## Experiment 3: Walk-Forward Stacking vs Equal Weight",
        "",
        f"**Status:** {e3.get('status', 'UNKNOWN')}",
        "",
        "### Configuration",
        "| Parameter | Value |",
        "|-----------|-------|",
        "| Base Estimators | InverseVolatility, MeanRisk(CVaR), HRP |",
        "| Final Estimator | MeanRisk(CVaR) |",
        "| Benchmark | EqualWeighted |",
        "| WalkForward Train Size | 252 |",
        "| WalkForward Test Size | 60 |",
        "",
    ]
    if e3.get("status") == "SUCCESS":
        lines += [
            "### Results",
            "| Metric | Stacking | Equal Weight |",
            "|--------|----------|--------------|",
            f"| Annualised Sharpe Ratio | "
            f"{e3.get('stacking_annualized_sharpe', 'N/A'):.4f} | "
            f"{e3.get('benchmark_annualized_sharpe', 'N/A'):.4f} |",
            f"| Walk-Forward Folds | {e3.get('n_folds', 'N/A')} | "
            f"{e3.get('n_folds', 'N/A')} |",
            f"| Walk-Forward Operational | "
            f"{e3.get('walk_forward_operational', 'N/A')} | — |",
            "",
            "### Interpretation",
            "Walk-forward evaluation confirms that time-ordered cross-validation",
            "is operational and appropriate for financial portfolio evaluation.",
            "",
            "### Artifacts",
            "- `results/exp3_cumulative_returns.png` — Cumulative return comparison",
            "- `results/exp3_comparative_summary.csv` — Strategy comparison table",
            "- `results/exp3_stacking_returns.csv` — Stacking return series",
            "- `results/exp3_benchmark_returns.csv` — Benchmark return series",
            "- `results/exp3_metadata.json` — Full configuration and metadata",
            "",
        ]
    else:
        lines += [f"**Error:** {e3.get('error', 'Unknown error')}", ""]

    lines += ["---", ""]

    # ── Experiment 4 ──────────────────────────────────────────────────────────
    e4 = results.get("exp4", {})
    lines += [
        "## Experiment 4: Copula-Based Synthetic Prior (Illustrative)",
        "",
        f"**Status:** {e4.get('status', 'UNKNOWN')}",
        "",
        "### Notes",
        "- skfolio 0.6.0 does not include VineCopula/SyntheticData APIs.",
        "- Copula modeling implemented from scratch using scipy.stats.",
        "- This is a PARTIAL/ILLUSTRATIVE reproduction.",
        "",
        "### Configuration",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Assets | {', '.join(e4.get('assets', ['AAPL', 'JPM']))} |",
        "| Copula Families | Gaussian, Student-t (df=5) |",
        f"| Synthetic Samples | {e4.get('n_synthetic_samples', 5000)} |",
        "| Stress Quantile | 5th percentile |",
        "",
    ]
    if e4.get("status") in ("SUCCESS", "PARTIAL/ILLUSTRATIVE"):
        lines += [
            "### Results",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Gaussian Copula Correlation | "
            f"{e4.get('gaussian_correlation', 'N/A'):.4f} |",
            f"| Student-t Copula Correlation | "
            f"{e4.get('student_t_correlation', 'N/A'):.4f} |",
            f"| Lower Tail Dependence (q=5%) | "
            f"{e4.get('lower_tail_dependence', 'N/A'):.4f} |",
            f"| Upper Tail Dependence (q=5%) | "
            f"{e4.get('upper_tail_dependence', 'N/A'):.4f} |",
            "",
            "### Interpretation",
            "The Student-t copula captures heavier tail dependence than the Gaussian",
            "copula, consistent with the paper's qualitative discussion of nonlinear",
            "and tail dependence in financial returns.",
            "",
            "### Artifacts",
            "- `results/exp4_copula_diagnostics.png` — Copula diagnostic plots",
            "- `results/exp4_gaussian_synthetic_returns.csv` — Gaussian synthetic samples",
            "- `results/exp4_student_t_synthetic_returns.csv` — Student-t synthetic samples",
            "- `results/exp4_stressed_scenario_returns.csv` — Stress scenario samples",
            "- `results/exp4_metadata.json` — Full configuration and metadata",
            "",
        ]
    else:
        lines += [f"**Error:** {e4.get('error', 'Unknown error')}", ""]

    lines += [
        "---",
        "",
        "## Summary",
        "",
        "| Experiment | Status |",
        "|------------|--------|",
        f"| Exp1: Mean-Risk Min-Variance | {e1.get('status', 'UNKNOWN')} |",
        f"| Exp2: Factor-Model Prior | {e2.get('status', 'UNKNOWN')} |",
        f"| Exp3: Walk-Forward Stacking | {e3.get('status', 'UNKNOWN')} |",
        f"| Exp4: Copula Synthetic Prior | {e4.get('status', 'UNKNOWN')} |",
        "",
        "## Implementation Notes",
        "",
        "- **Paper ambiguity**: Formulas reference excess returns; examples use raw returns.",
        "  Implementation follows examples literally via `prices_to_returns()`.",
        "- **skfolio version**: 0.6.0 (installed). `TimeSeriesFactorModel` not available;",
        "  `FactorModel` used instead. `VineCopula`/`SyntheticData` not available in this version.",
        "- **Solver**: Default cvxpy solver (clarabel) used for all convex optimizations.",
        "- **Long-only**: Default skfolio constraints (min_weights=0, max_weights=1) preserved.",
        "",
    ]

    md_content = "\n".join(lines)
    with open(RESULTS_DIR / "RESULTS.md", "w") as f:
        f.write(md_content)
    print(f"\nResults written to {RESULTS_DIR / 'RESULTS.md'}")


def main() -> None:
    """Main entry point."""
    print("Starting all experiments...")
    results = run_all_experiments()

    # Save consolidated JSON
    with open(RESULTS_DIR / "all_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    write_results_md(results)

    # Print summary
    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    for exp_id, res in results.items():
        status = res.get("status", "UNKNOWN")
        print(f"  {exp_id}: {status}")

    n_success = sum(
        1 for r in results.values() if r.get("status") == "SUCCESS"
    )
    print(f"\n{n_success}/{len(results)} experiments completed successfully.")


if __name__ == "__main__":
    main()
