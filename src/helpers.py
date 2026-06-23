"""
Shared helpers for regime detection models.

Provides reusable functions for feature preparation, regime prediction,
probability handling, and regime labeling that work across any regime
detection model (HMM, GMM, Markov, etc.).
"""

from typing import Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def prepare_features(
    df: pd.DataFrame,
    feature_cols: list,
    scale: bool = True
) -> Tuple[np.ndarray, pd.Index, Optional[StandardScaler]]:
    """
    Prepare and optionally standardize features for any regime model.

    Drops missing values from the specified feature columns and optionally
    standardizes features using StandardScaler. Validates that all feature
    columns exist in the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with features.
    feature_cols : list
        List of column names to use as features.
    scale : bool, optional
        If True, standardize features using StandardScaler. Default is True.

    Returns
    -------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    cleaned_index : pd.Index
        Index of the cleaned data (original index after dropping NaNs).
    scaler : StandardScaler or None
        Fitted scaler object if scale=True, None otherwise.

    Raises
    ------
    ValueError
        If any feature column is not present in the DataFrame.
    """
    # Validate feature columns
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Columns not found in DataFrame: {missing_cols}")

    # Select features and drop missing values
    data = df[feature_cols].dropna()
    cleaned_index = data.index
    X = data.values

    # Optionally scale features
    scaler = None
    if scale:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    return X, cleaned_index, scaler


def predict_regimes(
    predictions: np.ndarray,
    index: pd.Index,
    name: str = "regime"
) -> pd.Series:
    """
    Convert model predictions to a pandas Series of regime labels.

    Parameters
    ----------
    predictions : np.ndarray
        Array of regime predictions (typically 0, 1, 2, ... n_components-1).
    index : pd.Index
        Index to assign to the output Series (typically original timestamps).
    name : str, optional
        Name for the returned Series. Default is "regime".

    Returns
    -------
    regimes : pd.Series
        Series of regime labels indexed by input index.
    """
    regimes = pd.Series(predictions, index=index, name=name)
    return regimes


def predict_probabilities(
    probabilities: np.ndarray,
    index: pd.Index,
    n_components: int,
    prefix: str = "regime"
) -> pd.DataFrame:
    """
    Convert model probabilities to a labeled pandas DataFrame.

    Parameters
    ----------
    probabilities : np.ndarray
        Array of shape (n_samples, n_components) with probabilities/soft assignments.
    index : pd.Index
        Index to assign to the output DataFrame (typically original timestamps).
    n_components : int
        Number of components/regimes.
    prefix : str, optional
        Prefix for column names. Default is "regime". Columns will be named
        "{prefix}_0", "{prefix}_1", etc.

    Returns
    -------
    probs : pd.DataFrame
        DataFrame of probabilities indexed by input index. Each row sums to 1.0
        (or approximately 1.0 for soft assignments).
    """
    columns = [f"{prefix}_{i}" for i in range(n_components)]
    probs = pd.DataFrame(probabilities, columns=columns, index=index)
    return probs


def summarize_regimes(
    df: pd.DataFrame,
    regimes: pd.Series,
    target_col: str
) -> pd.DataFrame:
    """
    Summarize statistics of a target variable grouped by regime.

    Groups the input DataFrame by regime and computes aggregated statistics
    for the specified target column.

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
    # Align target column with regimes
    aligned = df.loc[regimes.index, target_col]
    grouped = aligned.groupby(regimes)

    summary = grouped.agg(
        count=("count"),
        mean=("mean"),
        std=("std"),
        min=("min"),
        max=("max")
    )

    return summary


def label_regimes_by_volatility(
    df: pd.DataFrame,
    regimes: pd.Series,
    vol_col: str,
    name: str = "regime_label"
) -> pd.Series:
    """
    Assign human-readable labels to regimes based on average volatility.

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
        Column name representing volatility measure (e.g., absolute returns, VIX).
    name : str, optional
        Name for the returned Series. Default is "regime_label".

    Returns
    -------
    regime_labels : pd.Series
        Series of readable regime labels indexed by input regimes' index.
    """
    # Align volatility column with regimes
    aligned_vol = df.loc[regimes.index, vol_col]

    # Compute average volatility by regime
    avg_vol_by_regime = aligned_vol.groupby(regimes).mean()

    # Sort regimes by volatility
    sorted_regimes = avg_vol_by_regime.sort_values().index.tolist()
    n_regimes = len(sorted_regimes)

    # Create label mapping
    regime_label_map = {}

    if n_regimes == 1:
        regime_label_map[sorted_regimes[0]] = "calm/optimistic"
    elif n_regimes == 2:
        regime_label_map[sorted_regimes[0]] = "calm/optimistic"
        regime_label_map[sorted_regimes[1]] = "fear/stress"
    else:
        # More than 2 regimes
        regime_label_map[sorted_regimes[0]] = "calm/optimistic"
        regime_label_map[sorted_regimes[-1]] = "fear/stress"
        for regime in sorted_regimes[1:-1]:
            regime_label_map[regime] = "transition"

    # Map regimes to labels
    regime_labels = regimes.map(regime_label_map)
    regime_labels.name = name

    return regime_labels
