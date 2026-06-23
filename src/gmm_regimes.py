"""
Gaussian Mixture Model regime detection for time-series analysis.

This module provides GMM-specific functions to detect market regimes using
GaussianMixture from scikit-learn. Common data preparation and labeling helpers
are imported from regime_common.
"""

from typing import Optional
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from helpers import prepare_features, predict_regimes, predict_probabilities
from helpers import summarize_regimes, label_regimes_by_volatility

# Alias for backward compatibility and clarity
prepare_gmm_features = prepare_features


def fit_gmm(
    X: np.ndarray,
    n_components: int = 2,
    covariance_type: str = "full",
    random_state: int = 42
) -> GaussianMixture:
    """
    Fit a Gaussian Mixture Model.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    n_components : int, optional
        Number of mixture components. Default is 2.
    covariance_type : str, optional
        Type of covariance matrix. Options: 'full', 'tied', 'diag', 'spherical'.
        Default is 'full'.
    random_state : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    model : GaussianMixture
        Fitted Gaussian Mixture Model.
    """
    model = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state
    )
    model.fit(X)
    return model


# Regime prediction using shared helpers
def predict_gmm_regimes(
    model: GaussianMixture,
    X: np.ndarray,
    index: pd.Index
) -> pd.Series:
    """
    Predict regime labels using the fitted GMM.

    Uses model.predict(X) to generate hard cluster assignments. See regime_common.predict_regimes()
    for the underlying implementation.

    Parameters
    ----------
    model : GaussianMixture
        Fitted Gaussian Mixture Model.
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


def predict_gmm_probabilities(
    model: GaussianMixture,
    X: np.ndarray,
    index: pd.Index
) -> pd.DataFrame:
    """
    Predict regime probabilities using the fitted GMM.

    Uses model.predict_proba(X) to generate soft cluster assignments. See regime_common.predict_probabilities()
    for the underlying implementation.

    Parameters
    ----------
    model : GaussianMixture
        Fitted Gaussian Mixture Model.
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    index : pd.Index
        Index to assign to the output DataFrame (typically original timestamps).

    Returns
    -------
    probs : pd.DataFrame
        DataFrame of regime probabilities with columns named "regime_0", "regime_1", etc.
        Indexed by input index. Each row sums to 1.0.
    """
    regime_probs = model.predict_proba(X)
    return predict_probabilities(regime_probs, index, model.n_components, prefix="regime")


# Summarization and labeling using shared helpers
def summarize_gmm_regimes(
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


def label_gmm_regimes_by_volatility(
    df: pd.DataFrame,
    regimes: pd.Series,
    vol_col: str
) -> pd.Series:
    """
    Assign human-readable labels to GMM regimes based on volatility.

    See regime_common.label_regimes_by_volatility() for the underlying implementation.

    Labels are assigned as follows:
    - Lowest volatility regime: "calm/optimistic"
    - Highest volatility regime: "fear/stress"
    - Middle regimes (if n_components > 2): "transition"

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


def select_gmm_by_bic(
    X: np.ndarray,
    component_range: range = range(2, 6),
    covariance_type: str = "full",
    random_state: int = 42
) -> pd.DataFrame:
    """
    Fit GMMs with different numbers of components and compare via BIC/AIC.

    This function helps select the optimal number of mixture components by
    comparing information criteria. Lower BIC/AIC values indicate better models.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    component_range : range, optional
        Range of component numbers to test. Default is range(2, 6).
    covariance_type : str, optional
        Type of covariance matrix. Options: 'full', 'tied', 'diag', 'spherical'.
        Default is 'full'.
    random_state : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    results : pd.DataFrame
        DataFrame with columns n_components, bic, aic. Sorted by BIC (ascending).
    """
    results = []

    for n_components in component_range:
        model = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            random_state=random_state
        )
        model.fit(X)

        results.append({
            'n_components': n_components,
            'bic': model.bic(X),
            'aic': model.aic(X)
        })

    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('bic').reset_index(drop=True)

    return df_results

