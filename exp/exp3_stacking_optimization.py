"""
Experiment 3: Replication of Stacking Optimization with Walk-Forward Validation versus Equal-Weight Benchmark.

This experiment reproduces Section 3 from the paper, demonstrating portfolio stacking using
time-series-aware evaluation with WalkForward cross-validation.

Key parameters (from paper):
- Base estimators: InverseVolatility, MeanRisk(CVaR), HierarchicalRiskParity
- Final estimator: MeanRisk(CVaR)
- Benchmark: EqualWeighted
- WalkForward: train_size=252, test_size=60
- Risk measure for MeanRisk: CVaR
"""

import logging
from pathlib import Path
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd

from skfolio import RiskMeasure
from skfolio.model_selection import WalkForward, cross_val_predict
from skfolio.optimization import (
    MeanRisk,
    InverseVolatility,
    HierarchicalRiskParity,
    EqualWeighted,
    StackingOptimization
)
from skfolio.population import Population

from src.data import (
    load_sp500_prices,
    convert_to_returns,
    get_dataset_metadata,
    check_missing_values
)

logger = logging.getLogger(__name__)


def create_base_estimators() -> List[Tuple[str, Any]]:
    """
    Create the three paper-specified base estimators.
    
    Returns
    -------
    List[Tuple[str, Any]]
        List of (name, estimator) tuples.
    """
    logger.info("Creating base estimators:")
    
    # Base estimator 1: Inverse Volatility
    inverse_vol = InverseVolatility()
    logger.info(f"  1. InverseVolatility (default parameters)")
    
    # Base estimator 2: MeanRisk with CVaR
    mean_risk_cvar = MeanRisk(
        risk_measure=RiskMeasure.CVAR
    )
    logger.info(f"  2. MeanRisk with CVaR risk measure")
    
    # Base estimator 3: Hierarchical Risk Parity
    hrp = HierarchicalRiskParity()
    logger.info(f"  3. HierarchicalRiskParity (default parameters)")
    
    estimators = [
        ('inverse_vol', inverse_vol),
        ('mean_risk_cvar', mean_risk_cvar),
        ('hrp', hrp)
    ]
    
    return estimators


def create_final_estimator() -> MeanRisk:
    """
    Create the final stacking estimator (MeanRisk with CVaR).
    
    Returns
    -------
    MeanRisk
        Final estimator for stacking.
    """
    logger.info("Creating final estimator: MeanRisk with CVaR")
    
    final_estimator = MeanRisk(
        risk_measure=RiskMeasure.CVAR
    )
    
    return final_estimator


def create_stacking_optimizer(
    base_estimators: List[Tuple[str, Any]],
    final_estimator: MeanRisk,
    cv: WalkForward
) -> StackingOptimization:
    """
    Create StackingOptimization with base and final estimators.
    
    Parameters
    ----------
    base_estimators : List[Tuple[str, Any]]
        List of base estimator tuples.
    final_estimator : MeanRisk
        Final stacking estimator.
    cv : WalkForward
        Cross-validation strategy (used for external evaluation, not internal).
        
    Returns
    -------
    StackingOptimization
        Configured stacking optimizer.
    """
    logger.info("Creating StackingOptimization...")
    
    # Use a simple KFold for internal stacking CV to avoid conflicts
    from sklearn.model_selection import KFold
    internal_cv = KFold(n_splits=3, shuffle=False)
    
    stacking = StackingOptimization(
        estimators=base_estimators,
        final_estimator=final_estimator,
        cv=internal_cv,
        n_jobs=-1
    )
    
    return stacking


def create_walk_forward_cv(
    train_size: int = 252,
    test_size: int = 60
) -> WalkForward:
    """
    Create WalkForward cross-validator with paper-specified parameters.
    
    Parameters
    ----------
    train_size : int, default=252
        Training window size (1 year of daily data).
    test_size : int, default=60
        Test window size (approximately 3 months).
        
    Returns
    -------
    WalkForward
        Configured walk-forward cross-validator.
    """
    logger.info(f"Creating WalkForward cross-validator:")
    logger.info(f"  - Train size: {train_size}")
    logger.info(f"  - Test size: {test_size}")
    
    cv = WalkForward(
        train_size=train_size,
        test_size=test_size
    )
    
    return cv


def evaluate_with_walk_forward(
    estimator: Any,
    X: pd.DataFrame,
    cv: WalkForward,
    name: str
) -> Any:
    """
    Evaluate estimator using walk-forward cross-validation.
    
    Parameters
    ----------
    estimator : Any
        Portfolio estimator to evaluate.
    X : pd.DataFrame
        Return data.
    cv : WalkForward
        Cross-validation strategy.
    name : str
        Name for logging.
        
    Returns
    -------
    Any
        Cross-validation predictions (MultiPeriodPortfolio or Population).
    """
    logger.info(f"Evaluating {name} with walk-forward cross-validation...")
    
    # Use skfolio's cross_val_predict for portfolio evaluation
    predictions = cross_val_predict(estimator, X, cv=cv)
    
    logger.info(f"  - Predictions type: {type(predictions).__name__}")
    
    return predictions


def create_population_summary(
    portfolios: Any,
    name: str
) -> pd.DataFrame:
    """
    Create summary for portfolio population.
    
    Parameters
    ----------
    portfolios : Any
        Portfolio or Population object.
    name : str
        Name for the portfolio.
        
    Returns
    -------
    pd.DataFrame
        Summary statistics.
    """
    logger.info(f"Creating summary for {name}...")
    
    # If it's a single MultiPeriodPortfolio, wrap it in Population
    if hasattr(portfolios, 'portfolios'):
        # It's already a MultiPeriodPortfolio or Population
        if hasattr(portfolios, 'summary'):
            summary = portfolios.summary()
        else:
            # Create Population from portfolios
            population = Population(portfolios.portfolios)
            summary = population.summary()
    else:
        # Create Population
        population = Population([portfolios])
        summary = population.summary()
    
    return summary


def validate_fold_schedule(
    cv: WalkForward,
    X: pd.DataFrame,
    train_size: int = 252,
    test_size: int = 60
) -> Dict[str, Any]:
    """
    Validate that fold schedule is correct.
    
    Parameters
    ----------
    cv : WalkForward
        Cross-validator.
    X : pd.DataFrame
        Data used for validation.
    train_size : int, default=252
        Expected training size.
    test_size : int, default=60
        Expected test size.
        
    Returns
    -------
    Dict[str, Any]
        Validation results.
    """
    logger.info("Validating fold schedule...")
    
    # Get fold indices
    splits = list(cv.split(X))
    
    validation_results = {
        "num_folds": len(splits),
        "train_sizes": [],
        "test_sizes": [],
        "all_train_correct": True,
        "all_test_correct": True,
        "chronological_order": True
    }
    
    prev_test_end = None
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        train_size_actual = len(train_idx)
        test_size_actual = len(test_idx)
        
        validation_results["train_sizes"].append(train_size_actual)
        validation_results["test_sizes"].append(test_size_actual)
        
        # Check sizes
        if train_size_actual != train_size:
            validation_results["all_train_correct"] = False
        if test_size_actual != test_size:
            validation_results["all_test_correct"] = False
        
        # Check chronological order
        if prev_test_end is not None:
            if train_idx[0] <= prev_test_end:
                validation_results["chronological_order"] = False
        
        prev_test_end = test_idx[-1]
        
        logger.info(f"  Fold {fold_idx + 1}: train={train_size_actual}, test={test_size_actual}")
    
    logger.info(f"Validation results: {validation_results}")
    
    return validation_results


def run_experiment_3() -> Dict[str, Any]:
    """
    Run Experiment 3: Stacking Optimization with Walk-Forward Validation.
    
    Returns
    -------
    Dict[str, Any]
        Experiment results and metadata.
    """
    logger.info("=" * 80)
    logger.info("EXPERIMENT 3: Stacking Optimization with Walk-Forward Validation")
    logger.info("=" * 80)
    
    # Step 1: Load and prepare data
    logger.info("Step 1: Loading S&P 500 price data...")
    prices = load_sp500_prices()
    
    dataset_metadata = get_dataset_metadata(prices)
    logger.info(f"Dataset: {dataset_metadata['n_assets']} assets, {dataset_metadata['n_observations']} observations")
    logger.info(f"Date range: {dataset_metadata['date_range']['start']} to {dataset_metadata['date_range']['end']}")
    
    # Step 2: Convert to returns
    logger.info("Step 2: Converting prices to returns...")
    returns_result = convert_to_returns(prices)
    
    # Handle tuple return (asset_returns, factor_returns) or single DataFrame
    if isinstance(returns_result, tuple):
        X = returns_result[0]  # Asset returns
    else:
        X = returns_result
    
    missing_info = check_missing_values(X)
    logger.info(f"Missing values: {missing_info['total_missing']}")
    logger.info(f"Return matrix shape: {X.shape}")
    
    # Step 3: Validate sufficient data for walk-forward
    train_size = 252
    test_size = 60
    min_required = train_size + test_size
    
    if len(X) < min_required:
        raise ValueError(f"Insufficient data: need at least {min_required} observations, got {len(X)}")
    
    # Step 4: Create WalkForward cross-validator
    logger.info("Step 3: Creating WalkForward cross-validator...")
    cv = create_walk_forward_cv(train_size=train_size, test_size=test_size)
    
    # Step 5: Validate fold schedule
    logger.info("Step 4: Validating fold schedule...")
    fold_validation = validate_fold_schedule(cv, X, train_size, test_size)
    
    # Step 6: Create base estimators
    logger.info("Step 5: Creating base estimators...")
    base_estimators = create_base_estimators()
    
    # Step 7: Create final estimator
    logger.info("Step 6: Creating final estimator...")
    final_estimator = create_final_estimator()
    
    # Step 8: Create stacking optimizer
    logger.info("Step 7: Creating stacking optimizer...")
    stacking_optimizer = create_stacking_optimizer(base_estimators, final_estimator, cv)
    
    # Step 9: Create benchmark (EqualWeighted)
    logger.info("Step 8: Creating EqualWeighted benchmark...")
    benchmark = EqualWeighted()
    
    # Step 10: Evaluate stacking with walk-forward
    logger.info("Step 9: Evaluating stacking optimizer...")
    stacking_predictions = evaluate_with_walk_forward(
        stacking_optimizer, X, cv, "Stacking"
    )
    
    # Step 11: Evaluate benchmark with walk-forward
    logger.info("Step 10: Evaluating EqualWeighted benchmark...")
    benchmark_predictions = evaluate_with_walk_forward(
        benchmark, X, cv, "EqualWeighted"
    )
    
    # Step 12: Create populations and summaries
    logger.info("Step 11: Creating portfolio summaries...")
    
    # Create Population for stacking
    if hasattr(stacking_predictions, 'portfolios'):
        stacking_population = Population(stacking_predictions.portfolios)
    else:
        stacking_population = Population([stacking_predictions])
    
    # Create Population for benchmark
    if hasattr(benchmark_predictions, 'portfolios'):
        benchmark_population = Population(benchmark_predictions.portfolios)
    else:
        benchmark_population = Population([benchmark_predictions])
    
    # Get summaries
    stacking_summary = stacking_population.summary()
    benchmark_summary = benchmark_population.summary()
    
    # Step 13: Create combined comparison
    logger.info("Step 12: Creating combined comparison...")
    
    # Combine both populations by converting to lists and creating new Population
    combined_population = Population(
        list(stacking_population) + list(benchmark_population)
    )
    
    combined_summary = combined_population.summary()
    
    # Step 14: Save results
    logger.info("Step 13: Saving results...")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Save fold schedule
    fold_schedule = {
        "num_folds": fold_validation["num_folds"],
        "train_size": train_size,
        "test_size": test_size,
        "fold_details": [
            {
                "fold": i + 1,
                "train_size": fold_validation["train_sizes"][i],
                "test_size": fold_validation["test_sizes"][i]
            }
            for i in range(len(fold_validation["train_sizes"]))
        ]
    }
    
    import json
    with open(results_dir / "exp3_fold_schedule.json", "w") as f:
        json.dump(fold_schedule, f, indent=2)
    
    # Save summaries
    stacking_summary.to_csv(results_dir / "exp3_stacking_summary.csv")
    benchmark_summary.to_csv(results_dir / "exp3_benchmark_summary.csv")
    combined_summary.to_csv(results_dir / "exp3_combined_summary.csv")
    
    # Save configuration
    config = {
        "experiment": "exp_3_stacking_optimization",
        "base_estimators": ["InverseVolatility", "MeanRisk(CVaR)", "HierarchicalRiskParity"],
        "final_estimator": "MeanRisk(CVaR)",
        "benchmark": "EqualWeighted",
        "walk_forward": {
            "train_size": train_size,
            "test_size": test_size
        },
        "dataset": dataset_metadata,
        "fold_validation": fold_validation
    }
    
    with open(results_dir / "exp3_configuration.json", "w") as f:
        json.dump(config, f, indent=2)
    
    # Step 15: Log results
    logger.info("=" * 80)
    logger.info("EXPERIMENT 3 COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"Number of folds: {fold_validation['num_folds']}")
    logger.info(f"Train size per fold: {train_size}")
    logger.info(f"Test size per fold: {test_size}")
    logger.info(f"All train sizes correct: {fold_validation['all_train_correct']}")
    logger.info(f"All test sizes correct: {fold_validation['all_test_correct']}")
    logger.info(f"Chronological order maintained: {fold_validation['chronological_order']}")
    
    # Log key metrics
    if 'annualized_sharpe_ratio' in stacking_summary.columns:
        stacking_sharpe = stacking_summary.loc['StackingOptimization', 'annualized_sharpe_ratio']
        benchmark_sharpe = benchmark_summary.loc['EqualWeighted', 'annualized_sharpe_ratio']
        logger.info(f"Stacking Sharpe Ratio: {stacking_sharpe:.4f}")
        logger.info(f"EqualWeighted Sharpe Ratio: {benchmark_sharpe:.4f}")
    
    return {
        "experiment": "exp_3",
        "dataset": dataset_metadata,
        "fold_validation": fold_validation,
        "stacking_summary": stacking_summary,
        "benchmark_summary": benchmark_summary,
        "combined_summary": combined_summary,
        "results_dir": str(results_dir)
    }


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run experiment
    results = run_experiment_3()
    
    # Print summary
    print("\n" + "=" * 80)
    print("Experiment 3 Results Summary:")
    print(f"  - Folds: {results['fold_validation']['num_folds']}")
    print(f"  - Train size: 252")
    print(f"  - Test size: 60")
    print(f"  - Chronological order: {results['fold_validation']['chronological_order']}")
    print(f"  - Results saved to: {results['results_dir']}")
    print("=" * 80)
