"""
Hidden Markov Model regime detection for time-series analysis.

This module provides HMM-specific functions to detect market regimes using
Gaussian HMM from hmmlearn. Common data preparation and labeling helpers
are imported from regime_common.
"""

from typing import Optional
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from helpers import prepare_features, predict_regimes, predict_probabilities
from helpers import summarize_regimes, label_regimes_by_volatility

# Alias for backward compatibility and clarity
prepare_hmm_features = prepare_features


def fit_gaussian_hmm(
    X: np.ndarray,
    n_components: int = 2,
    covariance_type: str = "full",
    n_iter: int = 1000,
    random_state: int = 42
) -> GaussianHMM:
    """
    Fit a Gaussian Hidden Markov Model.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    n_components : int, optional
        Number of hidden states. Default is 2.
    covariance_type : str, optional
        Type of covariance matrix. Options: 'full', 'tied', 'diag', 'spherical'.
        Default is 'full'.
    n_iter : int, optional
        Maximum number of EM iterations. Default is 1000.
    random_state : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    model : GaussianHMM
        Fitted Gaussian HMM model.
    """
    model = GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state
    )
    model.fit(X)
    return model


# Regime prediction using shared helpers
def predict_hmm_regimes(
    model: GaussianHMM,
    X: np.ndarray,
    index: pd.Index
) -> pd.Series:
    """
    Predict hidden regime labels using the fitted HMM.

    Uses model.predict(X) to generate hard assignments. See regime_common.predict_regimes()
    for the underlying implementation.

    Parameters
    ----------
    model : GaussianHMM
        Fitted Gaussian HMM model.
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    index : pd.Index
        Index to assign to the output Series (typically original timestamps).

    Returns
    -------
    regimes : pd.Series
        Series of regime labels (0, 1, ..., n_components-1) indexed by input index.
    """
    regime_predictions = model.predict(X)
    return predict_regimes(regime_predictions, index, name="regime")


def predict_hmm_probabilities(
    model: GaussianHMM,
    X: np.ndarray,
    index: pd.Index
) -> pd.DataFrame:
    """
    Predict regime probabilities using the fitted HMM.

    Uses model.predict_proba(X) to generate soft assignments. See regime_common.predict_probabilities()
    for the underlying implementation.

    Parameters
    ----------
    model : GaussianHMM
        Fitted Gaussian HMM model.
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    index : pd.Index
        Index to assign to the output DataFrame (typically original timestamps).

    Returns
    -------
    probs : pd.DataFrame
        DataFrame of regime probabilities with columns named "regime_0", "regime_1", etc.
        Indexed by input index. Each row sums to approximately 1.0.
    """
    regime_probs = model.predict_proba(X)
    return predict_probabilities(regime_probs, index, model.n_components, prefix="regime")


# Summarization and labeling using shared helpers
def summarize_hmm_regimes(
    df: pd.DataFrame,
    regimes: pd.Series,
    target_col: str
) -> pd.DataFrame:
    """
    Summarize statistics of a target variable by regime.

    See regime_common.summarize_regimes() for the underlying implementation.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing the target column.
    regimes : pd.Series
        Series of regime labels, must be aligned with df (same index).
    target_col : str
        Column name to summarize.

    Returns
    -------
    summary : pd.DataFrame
        Summary statistics by regime with columns: count, mean, std, min, max.
    """
    return summarize_regimes(df, regimes, target_col)


def label_hmm_regimes_by_volatility(
    df: pd.DataFrame,
    regimes: pd.Series,
    vol_col: str
) -> pd.Series:
    """
    Assign human-readable labels to HMM regimes based on volatility.

    See regime_common.label_regimes_by_volatility() for the underlying implementation.

    Labels are assigned as follows:
    - Lowest volatility regime: "calm/optimistic"
    - Highest volatility regime: "fear/stress"
    - Middle regimes (if more than 2): "transition"

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing the volatility column.
    regimes : pd.Series
        Series of regime labels, must be aligned with df (same index).
    vol_col : str
        Column name representing volatility measure.

    Returns
    -------
    regime_labels : pd.Series
        Series of readable regime labels indexed by input regimes' index.
    """
    return label_regimes_by_volatility(df, regimes, vol_col, name="regime_label")

