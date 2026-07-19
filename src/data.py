"""
Data loading and preprocessing utilities for skfolio experiments.

This module provides functions to load and preprocess financial data
using skfolio's built-in dataset loaders and preprocessing utilities.
"""

import logging
from typing import Tuple, Dict, Any

import pandas as pd
from sklearn.model_selection import train_test_split

from skfolio.datasets import load_sp500_dataset, load_factors_dataset
from skfolio.preprocessing import prices_to_returns

logger = logging.getLogger(__name__)


def load_sp500_prices() -> pd.DataFrame:
    """
    Load the built-in S&P 500 price dataset from skfolio.
    
    Returns
    -------
    pd.DataFrame
        DataFrame containing daily adjusted closing prices for S&P 500 constituents.
        Index is datetime, columns are ticker symbols.
    
    Raises
    ------
    ValueError
        If AAPL is not present in the dataset.
    """
    logger.info("Loading S&P 500 price dataset from skfolio...")
    prices = load_sp500_dataset()
    
    # Verify AAPL is present
    if "AAPL" not in prices.columns:
        raise ValueError(
            f"AAPL not found in dataset. Available tickers: {list(prices.columns[:10])}..."
        )
    
    logger.info(f"Loaded dataset with {len(prices.columns)} assets and {len(prices)} observations")
    logger.info(f"Date range: {prices.index.min()} to {prices.index.max()}")
    
    return prices


def load_factors_prices() -> pd.DataFrame:
    """
    Load the built-in factor price dataset from skfolio.
    
    Returns
    -------
    pd.DataFrame
        DataFrame containing factor prices aligned with asset data.
    """
    logger.info("Loading factor price dataset from skfolio...")
    factor_prices = load_factors_dataset()
    
    logger.info(f"Loaded factors dataset with {len(factor_prices.columns)} factors")
    logger.info(f"Factor names: {list(factor_prices.columns)}")
    
    return factor_prices


def convert_to_returns(
    prices: pd.DataFrame, 
    factor_prices: pd.DataFrame = None
) -> Tuple[pd.DataFrame, ...]:
    """
    Convert price data to returns using skfolio's preprocessing utility.
    
    Parameters
    ----------
    prices : pd.DataFrame
        Asset price data with datetime index and ticker columns.
    factor_prices : pd.DataFrame, optional
        Factor price data to be converted jointly with asset prices.
        
    Returns
    -------
    tuple
        If factor_prices is None, returns (asset_returns,).
        If factor_prices is provided, returns (asset_returns, factor_returns).
    """
    logger.info("Converting prices to returns...")
    
    if factor_prices is not None:
        # Joint conversion ensures time alignment
        asset_returns, factor_returns = prices_to_returns(prices, factor_prices)
        logger.info(f"Asset returns shape: {asset_returns.shape}")
        logger.info(f"Factor returns shape: {factor_returns.shape}")
        return asset_returns, factor_returns
    else:
        asset_returns = prices_to_returns(prices)
        logger.info(f"Asset returns shape: {asset_returns.shape}")
        return (asset_returns,)


def split_data_chronologically(
    X: pd.DataFrame,
    y: pd.DataFrame = None,
    test_size: float = 0.2,
    shuffle: bool = False,
    random_state: int = None
) -> Tuple:
    """
    Split data chronologically into train and test sets.
    
    Parameters
    ----------
    X : pd.DataFrame
        Asset return data.
    y : pd.DataFrame, optional
        Factor return data (must be aligned with X).
    test_size : float, default=0.2
        Proportion of data to use for testing.
    shuffle : bool, default=False
        Whether to shuffle data before splitting (should be False for time series).
    random_state : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    tuple
        If y is None, returns (X_train, X_test).
        If y is provided, returns (X_train, X_test, y_train, y_test).
    """
    logger.info(f"Splitting data chronologically with test_size={test_size}, shuffle={shuffle}...")
    
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=shuffle, random_state=random_state
        )
        logger.info(f"Train set: {X_train.shape[0]} observations")
        logger.info(f"Test set: {X_test.shape[0]} observations")
        return X_train, X_test, y_train, y_test
    else:
        X_train, X_test = train_test_split(
            X, test_size=test_size, shuffle=shuffle, random_state=random_state
        )
        logger.info(f"Train set: {X_train.shape[0]} observations")
        logger.info(f"Test set: {X_test.shape[0]} observations")
        return X_train, X_test


def get_dataset_metadata(prices: pd.DataFrame) -> Dict[str, Any]:
    """
    Extract metadata from a price dataset.
    
    Parameters
    ----------
    prices : pd.DataFrame
        Price data with datetime index.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary containing dataset metadata.
    """
    # Infer frequency from timestamp spacing
    time_diff = prices.index.to_series().diff()
    median_diff = time_diff.median()
    
    if median_diff.days == 1:
        frequency = "daily"
    elif median_diff.days == 7:
        frequency = "weekly"
    elif median_diff.days >= 28 and median_diff.days <= 31:
        frequency = "monthly"
    else:
        frequency = f"custom ({median_diff.days} days)"
    
    return {
        "n_assets": len(prices.columns),
        "n_observations": len(prices),
        "asset_list": list(prices.columns),
        "date_range": {
            "start": str(prices.index.min()),
            "end": str(prices.index.max())
        },
        "frequency": frequency,
        "has_aapl": "AAPL" in prices.columns
    }


def check_missing_values(data: pd.DataFrame, name: str = "data") -> Dict[str, Any]:
    """
    Check for missing values in a DataFrame.
    
    Parameters
    ----------
    data : pd.DataFrame
        Data to check for missing values.
    name : str, default="data"
        Name of the dataset for logging purposes.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary with missing value statistics.
    """
    missing_per_column = data.isna().sum()
    total_missing = missing_per_column.sum()
    missing_columns = missing_per_column[missing_per_column > 0]
    
    logger.info(f"Missing values in {name}: {total_missing} total")
    if len(missing_columns) > 0:
        logger.warning(f"Columns with missing values: {dict(missing_columns)}")
    
    return {
        "total_missing": int(total_missing),
        "missing_per_column": missing_per_column.to_dict(),
        "columns_with_missing": list(missing_columns.index)
    }
