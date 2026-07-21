# Market Regime Identification and Forecasting using Hidden-State Models

A Python framework for detecting and analyzing latent market regimes in high-frequency equity index data using **Markov Regime Switching (MRS)**, **Hidden Markov Models (HMM)**, and **Gaussian Mixture Models (GMM)**.

This project compares multiple unsupervised regime detection techniques to identify periods of market stress, characterize volatility regimes, and evaluate how different probabilistic models represent financial market dynamics.

---

## Motivation

Financial markets transition between periods of calm and stress rather than remaining stationary over time. These latent market regimes influence volatility, returns, and trading behavior.

The objective of this project is to:

- Detect hidden market regimes from historical market data
- Compare multiple statistical regime-switching methods
- Evaluate regime persistence and transition behavior
- Analyze whether different models identify similar periods of market stress
- Build a foundation for future regime forecasting using supervised machine learning

---

## Models Implemented

### Markov Regime Switching (MRS)

- Statsmodels MarkovRegression
- Two hidden regimes
- Regime-specific variances
- Smoothed posterior probabilities

Strengths:
- Explicit transition probabilities
- Strong persistence
- Well-suited for financial time series

---

### Hidden Markov Model (HMM)

- Gaussian Hidden Markov Model
- Multivariate feature inputs
- Hidden state transitions
- Posterior state probabilities

Strengths:
- Captures temporal dependence
- Learns multiple volatility states
- Most persistent and interpretable regimes

---

### Gaussian Mixture Model (GMM)

- Gaussian Mixture clustering
- Soft probabilistic assignments
- Full covariance estimation

Strengths:
- Excellent feature-space clustering
- Useful benchmark model

Limitations:
- Ignores temporal ordering
- Produces frequent regime switching

---

## Features

The models use market-derived features including:

- SPX Returns
- Log(VIX)
- Rolling realized volatility
- Additional engineered lagged and rolling statistics

Data are standardized prior to model fitting where appropriate.

---

## Repository Structure

```
.
├── notebooks/
│   └── 01_regime_analysis.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── helpers.py
│   ├── regimes.py
│   ├── hmm_regimes.py
│   ├── gmm_regimes.py
│   ├── run_regime_analysis.py
│   ├── regime_comparison.py
│   ├── regime_plots.py
│   ├── ml_features.py
│   ├── xgboost_models.py
│   ├── baselines.py
│   ├── evaluation.py
│   └── diagnostics.py
│
├── data/
├── figures/
└── README.md
```

---

## Analysis Pipeline

The workflow consists of:

1. Load and preprocess intraday SPX and VIX data
2. Construct volatility-based features
3. Fit:
   - Markov Regime Switching
   - Hidden Markov Model
   - Gaussian Mixture Model
4. Label regimes by volatility
5. Compute:
   - Regime characteristics
   - Persistence statistics
   - Model agreement
   - Probability confidence
6. Generate comparison visualizations

---

## Example Outputs

The project automatically generates:

- Regime probability plots
- Regime-shaded return series
- Regime timelines
- Scatter plots of clustered market states
- Persistence statistics
- Agreement matrices
- Regime summary tables

---

## Key Findings

### Hidden Markov Model

- Produced the clearest separation of market regimes
- Highest probability confidence
- Most persistent market states
- Strong identification of crisis periods

### Markov Regime Switching

- Effectively separated calm and crisis markets
- Simple and interpretable two-state model
- Captured major volatility events

### Gaussian Mixture Model

- Produced meaningful volatility clusters
- Switched regimes much more frequently
- Demonstrated the importance of temporal dependence in financial modeling

---

## Technologies

- Python
- NumPy
- Pandas
- scikit-learn
- hmmlearn
- statsmodels
- matplotlib

---

## Future Work

Planned extensions include:

- XGBoost regime transition prediction
- Walk-forward validation
- Additional market features
- Feature importance analysis
- Bayesian Hidden Markov Models
- Hierarchical HMMs
- Deep sequential models (LSTM / Transformer)
- Regime-aware trading strategy backtesting

---

## Installation

```bash
git clone https://github.com/yourusername/market-regime-identification.git

cd market-regime-identification

pip install -r requirements.txt
```

---

## Running the Project

Launch the notebook:

```bash
jupyter notebook notebooks/01_regime_analysis.ipynb
```

or execute the pipeline directly:

```python
from src.run_regime_analysis import (
    run_markov_switching_analysis,
    run_hmm_analysis,
    run_gmm_analysis
)
```

---

## Project Goals

This project was developed to explore how probabilistic latent-state models can characterize changing market conditions and provide a foundation for future predictive modeling of financial regimes.

Although originally built as an independent research project, the codebase was designed to be modular and extensible so additional models and forecasting approaches can be integrated with minimal changes.

---

## License

MIT License
