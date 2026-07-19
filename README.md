# Skfolio Replication Experiments

This repository contains comprehensive implementations of three experiments replicating key findings from the skfolio portfolio optimization library paper.

## Overview

The experiments demonstrate:
1. **Overfitting in Mean-Risk Optimization** - Training efficient frontiers dominate test frontiers
2. **Factor-Model Prior Integration** - Modular integration of priors using Ridge regression
3. **Stacking with Walk-Forward Validation** - Time-series-aware portfolio model comparison

## Repository Structure

```
.
├── data/                    # Data storage (auto-populated)
├── src/                     # Core utilities
│   ├── __init__.py
│   └── data.py             # Data loading and preprocessing
├── exp/                     # Experiment implementations
│   ├── __init__.py
│   ├── exp1_efficient_frontier.py
│   ├── exp2_factor_model_prior.py
│   └── exp3_stacking_optimization.py
├── tests/                   # Test suite
│   ├── __init__.py
│   └── test_experiments.py
├── results/                 # Experiment outputs
│   ├── RESULTS.md          # Comprehensive results document
│   └── [experiment artifacts]
├── run_all_experiments.py   # Main runner script
├── README.md               # This file
└── requirements.txt        # Dependencies
```

## Installation

```bash
# Install required dependencies
pip install -r requirements.txt

# Or install skfolio directly
pip install skfolio
```

## Quick Start

Run all experiments:

```bash
python run_all_experiments.py
```

This will:
1. Execute all three experiments sequentially
2. Generate visualizations and data files
3. Create comprehensive RESULTS.md document
4. Save all artifacts in the `results/` directory

## Experiments

### Experiment 1: Mean-Risk Efficient Frontier Overfitting

**Objective:** Reproduce Figure 1 / Section 2.1 demonstrating overfitting in portfolio optimization.

**Key Parameters:**
- Risk measure: Variance
- Objective: Minimize Risk
- Frontier points: 100
- AAPL max weight: 20%
- L2 regularization: 0.01
- Train/test split: 80/20 chronological

**Expected Outcome:** Training frontier dominates test frontier, confirming overfitting.

### Experiment 2: Factor-Model Prior Integration

**Objective:** Reproduce Section 2.2 demonstrating modular prior integration.

**Key Parameters:**
- Factor model with LoadingMatrixRegression
- Ridge regressor with alpha = 0.1
- Risk measure: Variance
- AAPL max weight: 20%
- L2 regularization: 0.01

**Expected Outcome:** Successful integration of factor priors into portfolio optimization.

### Experiment 3: Stacking Optimization with Walk-Forward Validation

**Objective:** Reproduce Section 3 demonstrating time-series-aware model comparison.

**Key Parameters:**
- Base estimators: InverseVolatility, MeanRisk(CVaR), HierarchicalRiskParity
- Final estimator: MeanRisk(CVaR)
- Benchmark: EqualWeighted
- WalkForward: train_size=252, test_size=60

**Expected Outcome:** Valid walk-forward evaluation with proper chronological folds.

## Running Individual Experiments

```bash
# Experiment 1 only
python exp/exp1_efficient_frontier.py

# Experiment 2 only
python exp/exp2_factor_model_prior.py

# Experiment 3 only
python exp/exp3_stacking_optimization.py
```

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test class
pytest tests/test_experiments.py::TestExperiment1Constraints -v

# Run with coverage
pytest tests/ --cov=src --cov=exp
```

## Results

All experiment results are saved in the `results/` directory:

- **RESULTS.md**: Comprehensive markdown document with all findings
- **all_results.json**: Machine-readable results
- **Experiment-specific artifacts**:
  - Frontier plots and data (Exp 1)
  - Configuration reports (Exp 2)
  - Fold schedules and comparison plots (Exp 3)

## Dependencies

Core dependencies:
- skfolio >= 0.1
- numpy >= 1.26.4
- pandas >= 2.2.2
- scikit-learn >= 1.5.1
- matplotlib
- pytest

See `requirements.txt` for complete list.

## Data

All experiments use skfolio's built-in datasets:
- S&P 500 price data (`load_sp500_dataset()`)
- Factor price data (`load_factors_dataset()`)

No external data download required.

## Methodology Adherence

This implementation strictly follows the paper's methodology:

✓ Exact parameter values as specified
✓ Chronological train/test splits (no shuffling)
✓ skfolio's native preprocessing utilities
✓ Paper-specified optimization settings
✓ Proper constraint enforcement
✓ Time-series-aware validation

## License

This project is for educational and research purposes. The skfolio library is available under its own license.

## References

1. skfolio Documentation: https://skfolio.org
2. skfolio GitHub: https://github.com/skfolio/skfolio
3. Original Paper: "skfolio: Python library for portfolio optimization"

## Contributing

Contributions are welcome! Please ensure:
- All tests pass
- Code follows existing style
- New features include tests
- Documentation is updated

## Citation

If you use this code in your research, please cite:

```bibtex
@software{skfolio_replication,
  title = {Skfolio Replication Experiments},
  author = {QCA Agent},
  year = {2026},
  url = {https://github.com/QuantCodeAutomata/qca-replication-of-mean-risk-efficient-frontier-overfi}
}
```
