"""
Experiment 1: Replication of Mean-Risk Efficient Frontier Overfitting Example.

This experiment reproduces Figure 1 / Section 2.1 from the paper, demonstrating
that the training efficient frontier dominates the test frontier, illustrating
overfitting from naive in-sample optimization.

Key parameters (from paper):
- Risk measure: Variance
- Objective: Minimize Risk
- Frontier points: 100
- AAPL max weight: 20%
- L2 regularization coefficient: 0.01
- Train/test split: 80/20 chronological
"""

import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from skfolio import RiskMeasure
from skfolio.optimization import MeanRisk
from skfolio.optimization.convex._base import ObjectiveFunction
from skfolio.population import Population

from src.data import (
    load_sp500_prices,
    convert_to_returns,
    split_data_chronologically,
    get_dataset_metadata,
    check_missing_values
)

logger = logging.getLogger(__name__)


def configure_mean_risk_optimizer(
    risk_measure: RiskMeasure = RiskMeasure.VARIANCE,
    objective_function: ObjectiveFunction = ObjectiveFunction.MINIMIZE_RISK,
    efficient_frontier_size: int = 100,
    aapl_max_weight: float = 0.2,
    l2_coef: float = 0.01
) -> MeanRisk:
    """
    Configure MeanRisk optimizer with paper-specified parameters.
    
    Parameters
    ----------
    risk_measure : RiskMeasure, default=RiskMeasure.VARIANCE
        Risk measure to optimize (Variance as per paper).
    objective_function : ObjectiveFunction, default=ObjectiveFunction.MINIMIZE_RISK
        Optimization objective (Minimize Risk as per paper).
    efficient_frontier_size : int, default=100
        Number of points on the efficient frontier.
    aapl_max_weight : float, default=0.2
        Maximum weight constraint for AAPL (20% as per paper).
    l2_coef : float, default=0.01
        L2 regularization coefficient (0.01 as per paper).
        
    Returns
    -------
    MeanRisk
        Configured MeanRisk optimizer.
    """
    logger.info(f"Configuring MeanRisk optimizer:")
    logger.info(f"  - Risk measure: {risk_measure}")
    logger.info(f"  - Objective: {objective_function}")
    logger.info(f"  - Efficient frontier size: {efficient_frontier_size}")
    logger.info(f"  - AAPL max weight: {aapl_max_weight}")
    logger.info(f"  - L2 regularization: {l2_coef}")
    
    # Create weight constraints - AAPL max 20%, others unconstrained (default long-only)
    # Note: skfolio uses bounds parameter for weight constraints
    # We need to specify bounds for all assets, with AAPL having upper bound 0.2
    
    optimizer = MeanRisk(
        objective_function=objective_function,
        risk_measure=risk_measure,
        efficient_frontier_size=efficient_frontier_size,
        l2_coef=l2_coef,
        # Constrain AAPL weight to maximum 20% using linear constraint
        linear_constraints=['AAPL <= 0.2']
    )
    
    return optimizer


def fit_optimizer_on_train(
    optimizer: MeanRisk,
    X_train: pd.DataFrame
) -> MeanRisk:
    """
    Fit the optimizer on training data only.
    
    Parameters
    ----------
    optimizer : MeanRisk
        Configured MeanRisk optimizer.
    X_train : pd.DataFrame
        Training return data.
        
    Returns
    -------
    MeanRisk
        Fitted optimizer.
    """
    logger.info(f"Fitting optimizer on training data ({X_train.shape[0]} observations)...")
    optimizer.fit(X_train)
    logger.info(f"Optimizer fitted successfully")
    return optimizer


def generate_frontier_portfolios(
    fitted_optimizer: MeanRisk,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> Tuple[Population, Population]:
    """
    Generate portfolio outputs for both training and test sets.
    
    Parameters
    ----------
    fitted_optimizer : MeanRisk
        Fitted MeanRisk optimizer.
    X_train : pd.DataFrame
        Training return data.
    X_test : pd.DataFrame
        Test return data.
        
    Returns
    -------
    tuple
        (train_portfolios, test_portfolios) as Population objects.
    """
    logger.info("Generating frontier portfolios for train and test sets...")
    
    # Predict on training data
    train_portfolios = fitted_optimizer.predict(X_train)
    logger.info(f"Generated {len(train_portfolios)} train portfolios")
    
    # Predict on test data
    test_portfolios = fitted_optimizer.predict(X_test)
    logger.info(f"Generated {len(test_portfolios)} test portfolios")
    
    return train_portfolios, test_portfolios


def extract_portfolio_summaries(
    train_portfolios: Population,
    test_portfolios: Population
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract portfolio summaries using skfolio's .summary() method.
    
    Parameters
    ----------
    train_portfolios : Population
        Training set portfolios.
    test_portfolios : Population
        Test set portfolios.
        
    Returns
    -------
    tuple
        (train_summary, test_summary) as DataFrames.
    """
    logger.info("Extracting portfolio summaries...")
    
    train_summary = train_portfolios.summary()
    test_summary = test_portfolios.summary()
    
    logger.info(f"Train summary shape: {train_summary.shape}")
    logger.info(f"Test summary shape: {test_summary.shape}")
    
    return train_summary, test_summary


def generate_frontier_visualization(
    train_portfolios: Population,
    test_portfolios: Population,
    save_path: Path
) -> None:
    """
    Generate frontier visualization with annualized mean vs annualized std.
    
    Parameters
    ----------
    train_portfolios : Population
        Training set portfolios.
    test_portfolios : Population
        Test set portfolios.
    save_path : Path
        Path to save the plot.
    """
    logger.info(f"Generating frontier visualization...")
    
    # Extract annualized mean and std for train portfolios
    train_means = [p.annualized_mean for p in train_portfolios]
    train_stds = [p.annualized_standard_deviation for p in train_portfolios]
    
    # Extract annualized mean and std for test portfolios
    test_means = [p.annualized_mean for p in test_portfolios]
    test_stds = [p.annualized_standard_deviation for p in test_portfolios]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot train frontier
    ax.scatter(train_stds, train_means, c='blue', alpha=0.6, s=50, label='Train Frontier')
    ax.plot(train_stds, train_means, c='blue', alpha=0.4, linewidth=2)
    
    # Plot test frontier
    ax.scatter(test_stds, test_means, c='red', alpha=0.6, s=50, label='Test Frontier')
    ax.plot(test_stds, test_means, c='red', alpha=0.4, linewidth=2)
    
    ax.set_xlabel('Annualized Standard Deviation', fontsize=12)
    ax.set_ylabel('Annualized Mean Return', fontsize=12)
    ax.set_title('Efficient Frontier: Train vs Test (Overfitting Demonstration)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Frontier visualization saved to {save_path}")


def validate_frontier_constraints(
    train_portfolios: Population,
    aapl_max_weight: float = 0.2,
    tolerance: float = 1e-6
) -> Dict[str, Any]:
    """
    Validate that frontier portfolios satisfy constraints.
    
    Parameters
    ----------
    train_portfolios : Population
        Training set portfolios to validate.
    aapl_max_weight : float, default=0.2
        Maximum allowed AAPL weight.
    tolerance : float, default=1e-6
        Numerical tolerance for constraint validation.
        
    Returns
    -------
    Dict[str, Any]
        Validation results.
    """
    logger.info("Validating frontier constraints...")
    
    n_portfolios = len(train_portfolios)
    budget_violations = 0
    aapl_violations = 0
    max_aapl_weight = 0.0
    
    for i, portfolio in enumerate(train_portfolios):
        weights = portfolio.weights
        assets = portfolio.assets
        
        # Check budget constraint (weights sum to 1)
        weight_sum = np.sum(weights)
        if abs(weight_sum - 1.0) > tolerance:
            budget_violations += 1
            logger.warning(f"Portfolio {i}: Budget constraint violated (sum={weight_sum})")
        
        # Check AAPL max weight constraint
        if "AAPL" in assets:
            aapl_idx = list(assets).index("AAPL")
            aapl_weight = weights[aapl_idx]
            max_aapl_weight = max(max_aapl_weight, aapl_weight)
            if aapl_weight > aapl_max_weight + tolerance:
                aapl_violations += 1
                logger.warning(f"Portfolio {i}: AAPL weight constraint violated ({aapl_weight:.4f} > {aapl_max_weight})")
    
    validation_results = {
        "n_portfolios": n_portfolios,
        "expected_n_portfolios": 100,
        "budget_violations": budget_violations,
        "aapl_violations": aapl_violations,
        "max_aapl_weight": max_aapl_weight,
        "aapl_max_allowed": aapl_max_weight,
        "budget_constraint_satisfied": budget_violations == 0,
        "aapl_constraint_satisfied": aapl_violations == 0
    }
    
    logger.info(f"Validation results: {validation_results}")
    
    return validation_results


def compare_train_test_frontiers(
    train_summary: pd.DataFrame,
    test_summary: pd.DataFrame
) -> Dict[str, Any]:
    """
    Qualitatively compare train and test frontiers.
    
    Parameters
    ----------
    train_summary : pd.DataFrame
        Training portfolio summary.
    test_summary : pd.DataFrame
        Test portfolio summary.
        
    Returns
    -------
    Dict[str, Any]
        Comparison results.
    """
    logger.info("Comparing train and test frontiers...")
    
    # Extract annualized metrics from summary (rows are metrics, columns are portfolios)
    # Values are strings with '%' so we need to parse them
    def parse_percentage(val):
        """Parse percentage string to float."""
        if isinstance(val, str):
            return float(val.replace('%', '')) / 100.0
        return float(val)
    
    train_means = np.array([parse_percentage(v) for v in train_summary.loc['Annualized Mean'].values])
    train_stds = np.array([parse_percentage(v) for v in train_summary.loc['Annualized Standard Deviation'].values])
    test_means = np.array([parse_percentage(v) for v in test_summary.loc['Annualized Mean'].values])
    test_stds = np.array([parse_percentage(v) for v in test_summary.loc['Annualized Standard Deviation'].values])
    
    # For each test portfolio, find the train portfolio with closest std
    # and check if train mean is higher (dominance)
    dominance_count = 0
    total_comparisons = len(test_stds)
    
    for i, test_std in enumerate(test_stds):
        # Find closest train std
        closest_idx = np.argmin(np.abs(train_stds - test_std))
        if train_means[closest_idx] >= test_means[i]:
            dominance_count += 1
    
    dominance_ratio = dominance_count / total_comparisons if total_comparisons > 0 else 0
    
    comparison_results = {
        "train_mean_range": (float(train_means.min()), float(train_means.max())),
        "test_mean_range": (float(test_means.min()), float(test_means.max())),
        "train_std_range": (float(train_stds.min()), float(train_stds.max())),
        "test_std_range": (float(test_stds.min()), float(test_stds.max())),
        "dominance_count": dominance_count,
        "total_comparisons": total_comparisons,
        "dominance_ratio": dominance_ratio,
        "train_dominates_test": dominance_ratio > 0.5
    }
    
    logger.info(f"Frontier comparison: Train dominates test in {dominance_count}/{total_comparisons} cases ({dominance_ratio:.2%})")
    
    return comparison_results


def save_frontier_data(
    train_portfolios: Population,
    test_portfolios: Population,
    save_path: Path
) -> None:
    """
    Save frontier point-level data including weights and performance statistics.
    
    Parameters
    ----------
    train_portfolios : Population
        Training set portfolios.
    test_portfolios : Population
        Test set portfolios.
    save_path : Path
        Path to save the data.
    """
    logger.info(f"Saving frontier data to {save_path}...")
    
    # Extract data for each portfolio
    train_data = []
    for i, portfolio in enumerate(train_portfolios):
        portfolio_data = {
            'portfolio_id': i,
            'set': 'train',
            'annualized_mean': portfolio.annualized_mean,
            'annualized_standard_deviation': portfolio.annualized_standard_deviation,
            'annualized_sharpe_ratio': portfolio.annualized_sharpe_ratio,
        }
        # Add weights with asset names
        assets = portfolio.assets
        weights = portfolio.weights
        for j, asset in enumerate(assets):
            portfolio_data[f'weight_{asset}'] = weights[j]
        train_data.append(portfolio_data)
    
    test_data = []
    for i, portfolio in enumerate(test_portfolios):
        portfolio_data = {
            'portfolio_id': i,
            'set': 'test',
            'annualized_mean': portfolio.annualized_mean,
            'annualized_standard_deviation': portfolio.annualized_standard_deviation,
            'annualized_sharpe_ratio': portfolio.annualized_sharpe_ratio,
        }
        # Add weights with asset names
        assets = portfolio.assets
        weights = portfolio.weights
        for j, asset in enumerate(assets):
            portfolio_data[f'weight_{asset}'] = weights[j]
        test_data.append(portfolio_data)
    
    # Combine and save
    all_data = train_data + test_data
    df = pd.DataFrame(all_data)
    df.to_csv(save_path, index=False)
    
    logger.info(f"Frontier data saved with {len(df)} rows")


def run_experiment_1(
    results_dir: Path,
    aapl_max_weight: float = 0.2,
    l2_coef: float = 0.01,
    efficient_frontier_size: int = 100,
    test_size: float = 0.2
) -> Dict[str, Any]:
    """
    Run Experiment 1: Mean-Risk Efficient Frontier Overfitting.
    
    Parameters
    ----------
    results_dir : Path
        Directory to save results.
    aapl_max_weight : float, default=0.2
        Maximum AAPL weight constraint.
    l2_coef : float, default=0.01
        L2 regularization coefficient.
    efficient_frontier_size : int, default=100
        Number of frontier points.
    test_size : float, default=0.2
        Test set proportion.
        
    Returns
    -------
    Dict[str, Any]
        Experiment results and metrics.
    """
    logger.info("=" * 80)
    logger.info("EXPERIMENT 1: Mean-Risk Efficient Frontier Overfitting")
    logger.info("=" * 80)
    
    # Step 1: Load data
    prices = load_sp500_prices()
    dataset_metadata = get_dataset_metadata(prices)
    
    # Step 2: Convert to returns
    (returns,) = convert_to_returns(prices)
    missing_stats = check_missing_values(returns, "returns")
    
    # Step 3: Split data chronologically
    X_train, X_test = split_data_chronologically(returns, test_size=test_size, shuffle=False)
    
    # Step 4: Configure optimizer
    optimizer = configure_mean_risk_optimizer(
        risk_measure=RiskMeasure.VARIANCE,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        efficient_frontier_size=efficient_frontier_size,
        aapl_max_weight=aapl_max_weight,
        l2_coef=l2_coef
    )
    
    # Step 5: Fit on training data
    fitted_optimizer = fit_optimizer_on_train(optimizer, X_train)
    
    # Step 6: Generate frontier portfolios
    train_portfolios, test_portfolios = generate_frontier_portfolios(
        fitted_optimizer, X_train, X_test
    )
    
    # Step 7: Extract summaries
    train_summary, test_summary = extract_portfolio_summaries(train_portfolios, test_portfolios)
    
    # Step 8: Generate visualization
    plot_path = results_dir / "exp1_frontier_plot.png"
    generate_frontier_visualization(train_portfolios, test_portfolios, plot_path)
    
    # Step 9: Validate constraints
    validation_results = validate_frontier_constraints(
        train_portfolios, aapl_max_weight=aapl_max_weight
    )
    
    # Step 10: Compare frontiers
    comparison_results = compare_train_test_frontiers(train_summary, test_summary)
    
    # Step 11: Save frontier data
    frontier_data_path = results_dir / "exp1_frontier_data.csv"
    save_frontier_data(train_portfolios, test_portfolios, frontier_data_path)
    
    # Compile results
    experiment_results = {
        "experiment_id": "exp_1",
        "title": "Mean-Risk Efficient Frontier Overfitting",
        "dataset_metadata": dataset_metadata,
        "missing_value_stats": missing_stats,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "optimizer_config": {
            "risk_measure": "VARIANCE",
            "objective_function": "MINIMIZE_RISK",
            "efficient_frontier_size": efficient_frontier_size,
            "aapl_max_weight": aapl_max_weight,
            "l2_coef": l2_coef
        },
        "validation_results": validation_results,
        "frontier_comparison": comparison_results,
        "train_summary": train_summary.to_dict(),
        "test_summary": test_summary.to_dict(),
        "artifacts": {
            "frontier_plot": str(plot_path),
            "frontier_data": str(frontier_data_path)
        }
    }
    
    logger.info("=" * 80)
    logger.info("EXPERIMENT 1 COMPLETED SUCCESSFULLY")
    logger.info(f"Train frontier dominates test: {comparison_results['train_dominates_test']}")
    logger.info(f"Dominance ratio: {comparison_results['dominance_ratio']:.2%}")
    logger.info("=" * 80)
    
    return experiment_results


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Run experiment
    results = run_experiment_1(results_dir)
    
    print("\nExperiment 1 Results Summary:")
    print(f"  - Dataset: {results['dataset_metadata']['n_assets']} assets, {results['dataset_metadata']['n_observations']} observations")
    print(f"  - Train/Test split: {results['train_size']}/{results['test_size']}")
    print(f"  - Frontier points: {results['validation_results']['n_portfolios']}")
    print(f"  - AAPL constraint satisfied: {results['validation_results']['aapl_constraint_satisfied']}")
    print(f"  - Budget constraint satisfied: {results['validation_results']['budget_constraint_satisfied']}")
    print(f"  - Train dominates test: {results['frontier_comparison']['train_dominates_test']}")
    print(f"  - Dominance ratio: {results['frontier_comparison']['dominance_ratio']:.2%}")
