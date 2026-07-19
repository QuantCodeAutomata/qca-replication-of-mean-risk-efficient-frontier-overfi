"""
Experiment 2: Replication of Factor-Model Prior Integration with Ridge-Based Loading Estimation.

This experiment reproduces Section 2.2 from the paper, demonstrating modular integration
of factor-model priors into portfolio optimization using Ridge regression with alpha=0.1.

Key parameters (from paper):
- Factor model prior with LoadingMatrixRegression
- Ridge regressor with alpha = 0.1
- Risk measure: Variance
- Objective: Minimize Risk
- AAPL max weight: 20%
- L2 regularization coefficient: 0.01
- Train/test split: 80/20 chronological
"""

import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from skfolio import RiskMeasure
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio.prior import FactorModel, LoadingMatrixRegression

from src.data import (
    load_sp500_prices,
    load_factors_prices,
    convert_to_returns,
    split_data_chronologically,
    get_dataset_metadata,
    check_missing_values
)

logger = logging.getLogger(__name__)


def configure_factor_model_prior(
    ridge_alpha: float = 0.1
) -> FactorModel:
    """
    Configure factor-model prior with Ridge-based loading estimation.
    
    Parameters
    ----------
    ridge_alpha : float, default=0.1
        Ridge regression alpha parameter (0.1 as per paper).
        
    Returns
    -------
    FactorModel
        Configured factor model prior estimator.
    """
    logger.info(f"Configuring FactorModel prior with Ridge(alpha={ridge_alpha})...")
    
    # Create Ridge regressor with specified alpha
    ridge_regressor = Ridge(alpha=ridge_alpha)
    
    # Wrap in LoadingMatrixRegression (skfolio 0.6.0 API uses linear_regressor parameter)
    loading_estimator = LoadingMatrixRegression(
        linear_regressor=ridge_regressor
    )
    
    # Create FactorModel with the loading estimator (skfolio 0.6.0 API)
    factor_prior = FactorModel(
        loading_matrix_estimator=loading_estimator
    )
    
    logger.info(f"FactorModel prior configured successfully")
    
    return factor_prior


def configure_mean_risk_with_prior(
    prior_estimator: FactorModel,
    risk_measure: RiskMeasure = RiskMeasure.VARIANCE,
    objective_function: ObjectiveFunction = ObjectiveFunction.MINIMIZE_RISK,
    aapl_max_weight: float = 0.2,
    l2_coef: float = 0.01
) -> MeanRisk:
    """
    Configure MeanRisk optimizer with factor-model prior.
    
    Parameters
    ----------
    prior_estimator : FactorModel
        Factor model prior estimator.
    risk_measure : RiskMeasure, default=RiskMeasure.VARIANCE
        Risk measure to optimize.
    objective_function : ObjectiveFunction, default=ObjectiveFunction.MINIMIZE_RISK
        Optimization objective.
    aapl_max_weight : float, default=0.2
        Maximum weight constraint for AAPL.
    l2_coef : float, default=0.01
        L2 regularization coefficient.
        
    Returns
    -------
    MeanRisk
        Configured MeanRisk optimizer with prior.
    """
    logger.info(f"Configuring MeanRisk optimizer with factor prior:")
    logger.info(f"  - Risk measure: {risk_measure}")
    logger.info(f"  - Objective: {objective_function}")
    logger.info(f"  - AAPL max weight: {aapl_max_weight}")
    logger.info(f"  - L2 regularization: {l2_coef}")
    
    optimizer = MeanRisk(
        risk_measure=risk_measure,
        objective_function=objective_function,
        max_weights={'AAPL': aapl_max_weight},
        l2_coef=l2_coef,
        prior_estimator=prior_estimator
    )
    
    return optimizer


def fit_optimizer_with_factors(
    optimizer: MeanRisk,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame
) -> MeanRisk:
    """
    Fit optimizer on training data with factor returns.
    
    Parameters
    ----------
    optimizer : MeanRisk
        Configured MeanRisk optimizer with prior.
    X_train : pd.DataFrame
        Training asset return data.
    y_train : pd.DataFrame
        Training factor return data.
        
    Returns
    -------
    MeanRisk
        Fitted optimizer.
    """
    logger.info(f"Fitting optimizer with factors on training data...")
    logger.info(f"  - Asset returns shape: {X_train.shape}")
    logger.info(f"  - Factor returns shape: {y_train.shape}")
    
    # Fit using scikit-learn-style interface with X (assets) and y (factors)
    optimizer.fit(X_train, y_train)
    
    logger.info(f"Optimizer fitted successfully. Weights shape: {optimizer.weights_.shape}")
    
    return optimizer


def extract_fitted_outputs(
    fitted_optimizer: MeanRisk,
    X_test: pd.DataFrame = None,
    y_test: pd.DataFrame = None
) -> Dict[str, Any]:
    """
    Extract all accessible fitted outputs from the optimizer.
    
    Parameters
    ----------
    fitted_optimizer : MeanRisk
        Fitted MeanRisk optimizer.
    X_test : pd.DataFrame, optional
        Test asset returns for evaluation.
    y_test : pd.DataFrame, optional
        Test factor returns for evaluation.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with fitted outputs.
    """
    logger.info("Extracting fitted outputs...")
    
    # Get weights as array and create dict with asset names
    weights = fitted_optimizer.weights_
    asset_names = fitted_optimizer.assets_ if hasattr(fitted_optimizer, 'assets_') else [f"Asset_{i}" for i in range(len(weights))]
    weights_dict = dict(zip(asset_names, weights))
    
    outputs = {
        "weights": weights_dict,
        "prior_estimator": fitted_optimizer.prior_estimator_ if hasattr(fitted_optimizer, 'prior_estimator_') else None
    }
    
    # Try to extract loading matrix if available
    if hasattr(fitted_optimizer, 'prior_estimator_'):
        prior_est = fitted_optimizer.prior_estimator_
        if hasattr(prior_est, 'loading_matrix_'):
            outputs["loading_matrix"] = prior_est.loading_matrix_
            logger.info(f"Loading matrix shape: {prior_est.loading_matrix_.shape}")
        if hasattr(prior_est, 'factor_returns_'):
            outputs["factor_returns"] = prior_est.factor_returns_
    
    # Optionally evaluate on test data
    if X_test is not None and y_test is not None:
        try:
            test_portfolio = fitted_optimizer.predict(X_test, y_test)
            outputs["test_portfolio_metrics"] = {
                "annualized_mean": test_portfolio.annualized_mean,
                "annualized_std": test_portfolio.annualized_std,
                "annualized_sharpe_ratio": test_portfolio.annualized_sharpe_ratio
            }
            logger.info(f"Test portfolio Sharpe ratio: {test_portfolio.annualized_sharpe_ratio:.4f}")
        except Exception as e:
            logger.warning(f"Could not evaluate on test data: {e}")
    
    logger.info(f"Extracted outputs: {list(outputs.keys())}")
    
    return outputs


def validate_constraints(
    fitted_optimizer: MeanRisk,
    asset_names: list,
    aapl_max_weight: float = 0.2,
    tolerance: float = 1e-6
) -> Dict[str, Any]:
    """
    Validate that fitted portfolio satisfies constraints.
    
    Parameters
    ----------
    fitted_optimizer : MeanRisk
        Fitted optimizer.
    asset_names : list
        List of asset names.
    aapl_max_weight : float, default=0.2
        Maximum allowed AAPL weight.
    tolerance : float, default=1e-6
        Numerical tolerance.
        
    Returns
    -------
    Dict[str, Any]
        Validation results.
    """
    logger.info("Validating portfolio constraints...")
    
    if not hasattr(fitted_optimizer, 'weights_'):
        return {"error": "No weights available"}
    
    weights = fitted_optimizer.weights_
    
    # Check budget constraint
    weight_sum = np.sum(weights)
    budget_satisfied = abs(weight_sum - 1.0) <= tolerance
    
    # Check AAPL constraint
    aapl_satisfied = True
    aapl_weight = None
    if "AAPL" in asset_names:
        aapl_idx = asset_names.index("AAPL")
        aapl_weight = weights[aapl_idx]
        aapl_satisfied = aapl_weight <= aapl_max_weight + tolerance
    
    validation_results = {
        "weight_sum": float(weight_sum),
        "budget_constraint_satisfied": budget_satisfied,
        "aapl_weight": float(aapl_weight) if aapl_weight is not None else None,
        "aapl_max_allowed": aapl_max_weight,
        "aapl_constraint_satisfied": aapl_satisfied
    }
    
    logger.info(f"Validation results: {validation_results}")
    
    return validation_results


def save_configuration_report(
    dataset_metadata: Dict[str, Any],
    factor_metadata: Dict[str, Any],
    prior_config: Dict[str, Any],
    optimizer_config: Dict[str, Any],
    fitted_outputs: Dict[str, Any],
    validation_results: Dict[str, Any],
    save_path: Path
) -> None:
    """
    Save structured configuration report.
    
    Parameters
    ----------
    dataset_metadata : Dict[str, Any]
        Asset dataset metadata.
    factor_metadata : Dict[str, Any]
        Factor dataset metadata.
    prior_config : Dict[str, Any]
        Prior estimator configuration.
    optimizer_config : Dict[str, Any]
        Optimizer configuration.
    fitted_outputs : Dict[str, Any]
        Fitted model outputs.
    validation_results : Dict[str, Any]
        Constraint validation results.
    save_path : Path
        Path to save the report.
    """
    logger.info(f"Saving configuration report to {save_path}...")
    
    report = {
        "experiment_id": "exp_2",
        "title": "Factor-Model Prior Integration",
        "dataset_metadata": dataset_metadata,
        "factor_metadata": factor_metadata,
        "prior_configuration": prior_config,
        "optimizer_configuration": optimizer_config,
        "fitted_outputs": {
            "weights": fitted_outputs.get("weights"),
            "solver_status": fitted_outputs.get("solver_status"),
            "test_portfolio_metrics": fitted_outputs.get("test_portfolio_metrics")
        },
        "validation_results": validation_results
    }
    
    # Save as JSON
    import json
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    logger.info(f"Configuration report saved")


def run_experiment_2(
    results_dir: Path,
    ridge_alpha: float = 0.1,
    aapl_max_weight: float = 0.2,
    l2_coef: float = 0.01,
    test_size: float = 0.2
) -> Dict[str, Any]:
    """
    Run Experiment 2: Factor-Model Prior Integration.
    
    Parameters
    ----------
    results_dir : Path
        Directory to save results.
    ridge_alpha : float, default=0.1
        Ridge regression alpha parameter.
    aapl_max_weight : float, default=0.2
        Maximum AAPL weight constraint.
    l2_coef : float, default=0.01
        L2 regularization coefficient.
    test_size : float, default=0.2
        Test set proportion.
        
    Returns
    -------
    Dict[str, Any]
        Experiment results and metrics.
    """
    logger.info("=" * 80)
    logger.info("EXPERIMENT 2: Factor-Model Prior Integration")
    logger.info("=" * 80)
    
    # Step 1: Load asset and factor data
    prices = load_sp500_prices()
    factor_prices = load_factors_prices()
    
    asset_metadata = get_dataset_metadata(prices)
    factor_metadata = get_dataset_metadata(factor_prices)
    
    # Step 2: Convert to aligned returns
    asset_returns, factor_returns = convert_to_returns(prices, factor_prices)
    
    asset_missing = check_missing_values(asset_returns, "asset_returns")
    factor_missing = check_missing_values(factor_returns, "factor_returns")
    
    # Step 3: Split data chronologically
    X_train, X_test, y_train, y_test = split_data_chronologically(
        asset_returns, factor_returns, test_size=test_size, shuffle=False
    )
    
    # Step 4: Configure factor model prior
    prior_estimator = configure_factor_model_prior(ridge_alpha=ridge_alpha)
    
    # Step 5: Configure MeanRisk optimizer with prior
    optimizer = configure_mean_risk_with_prior(
        prior_estimator=prior_estimator,
        risk_measure=RiskMeasure.VARIANCE,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        aapl_max_weight=aapl_max_weight,
        l2_coef=l2_coef
    )
    
    # Step 6: Fit optimizer with factors
    fitted_optimizer = fit_optimizer_with_factors(optimizer, X_train, y_train)
    
    # Step 7: Extract fitted outputs
    fitted_outputs = extract_fitted_outputs(fitted_optimizer, X_test, y_test)
    
    # Step 8: Validate constraints
    asset_names = list(X_train.columns)
    validation_results = validate_constraints(fitted_optimizer, asset_names, aapl_max_weight=aapl_max_weight)
    
    # Step 9: Save configuration report
    prior_config = {
        "type": "FactorModel",
        "loading_matrix_estimator": "LoadingMatrixRegression",
        "regressor": "Ridge",
        "ridge_alpha": ridge_alpha
    }
    
    optimizer_config = {
        "type": "MeanRisk",
        "risk_measure": "VARIANCE",
        "objective_function": "MINIMIZE_RISK",
        "aapl_max_weight": aapl_max_weight,
        "l2_coef": l2_coef,
        "has_prior": True
    }
    
    report_path = results_dir / "exp2_configuration_report.json"
    save_configuration_report(
        asset_metadata,
        factor_metadata,
        prior_config,
        optimizer_config,
        fitted_outputs,
        validation_results,
        report_path
    )
    
    # Compile results
    experiment_results = {
        "experiment_id": "exp_2",
        "title": "Factor-Model Prior Integration",
        "asset_metadata": asset_metadata,
        "factor_metadata": factor_metadata,
        "asset_missing_stats": asset_missing,
        "factor_missing_stats": factor_missing,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "prior_config": prior_config,
        "optimizer_config": optimizer_config,
        "solver_status": fitted_outputs.get("solver_status"),
        "validation_results": validation_results,
        "fitted_outputs_summary": {
            "has_weights": fitted_outputs.get("weights") is not None,
            "has_loading_matrix": "loading_matrix" in fitted_outputs,
            "test_portfolio_metrics": fitted_outputs.get("test_portfolio_metrics")
        },
        "artifacts": {
            "configuration_report": str(report_path)
        }
    }
    
    logger.info("=" * 80)
    logger.info("EXPERIMENT 2 COMPLETED SUCCESSFULLY")
    logger.info(f"Budget constraint satisfied: {validation_results.get('budget_constraint_satisfied', False)}")
    logger.info(f"AAPL constraint satisfied: {validation_results.get('aapl_constraint_satisfied', False)}")
    logger.info(f"Factor prior integrated: {fitted_outputs.get('solver_status') is not None}")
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
    results = run_experiment_2(results_dir)
    
    print("\nExperiment 2 Results Summary:")
    print(f"  - Assets: {results['asset_metadata']['n_assets']} tickers, {results['asset_metadata']['n_observations']} observations")
    print(f"  - Factors: {results['factor_metadata']['n_assets']} factors")
    print(f"  - Train/Test split: {results['train_size']}/{results['test_size']}")
    print(f"  - Ridge alpha: {results['prior_config']['ridge_alpha']}")
    print(f"  - Budget constraint satisfied: {results['validation_results'].get('budget_constraint_satisfied', False)}")
    print(f"  - AAPL constraint satisfied: {results['validation_results'].get('aapl_constraint_satisfied', False)}")
    print(f"  - Solver status: {results['solver_status']}")
