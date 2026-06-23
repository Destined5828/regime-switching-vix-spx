"""Markov regime-switching helpers for SPX/VIX time-series models.

This module uses statsmodels' MarkovRegression to fit regime-switching
models, extract smoothed regime probabilities, classify regimes, and produce
clean pandas summaries.
"""
from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression


def _get_model_index(model_fit: Any) -> pd.Index:
    if not hasattr(model_fit, "model"):
        return pd.RangeIndex(0)

    model = model_fit.model
    if hasattr(model, "data") and getattr(model.data, "row_labels", None) is not None:
        return pd.Index(model.data.row_labels)

    endog = getattr(model, "endog", None)
    if isinstance(endog, pd.Series):
        return endog.index
    if isinstance(endog, np.ndarray) and endog.ndim >= 1:
        return pd.RangeIndex(start=0, stop=endog.shape[0])
    return pd.RangeIndex(0)


def fit_markov_regression(
    series: pd.Series,
    k_regimes: int = 2,
    switching_variance: bool = True,
) -> Any:
    """Fit a Markov-switching regression model to a univariate series.

    Parameters
    ----------
    series:
        The target time series, ideally indexed by dates.
    k_regimes:
        Number of discrete regimes to estimate.
    switching_variance:
        Whether regime-specific variances are allowed.

    Returns
    -------
    results:
        Fitted MarkovRegression results object.
    """
    series = series.dropna()
    model = MarkovRegression(series, k_regimes=k_regimes, switching_variance=switching_variance)
    return model.fit(disp=False)


def get_regime_probabilities(model_fit: Any) -> pd.DataFrame:
    """Return smoothed marginal regime probabilities as a DataFrame.

    The returned DataFrame has the same index as the original series and one
    column per regime.
    """
    if hasattr(model_fit, "smoothed_marginal_probabilities"):
        probs = model_fit.smoothed_marginal_probabilities
    elif hasattr(model_fit, "filtered_marginal_probabilities"):
        probs = model_fit.filtered_marginal_probabilities
    else:
        raise AttributeError("model_fit has no marginal probabilities attribute")

    index = _get_model_index(model_fit)
    probs_df = pd.DataFrame(probs)
    # preserve the original model index when possible
    if probs_df.index.equals(pd.RangeIndex(start=0, stop=len(probs_df))) and len(index) == len(probs_df):
        probs_df.index = index

    if list(probs_df.columns) == list(range(probs_df.shape[1])):
        probs_df.columns = [f"regime_{i}" for i in range(probs_df.shape[1])]
    return probs_df


def _align_series_regimes(series: pd.Series, regimes: pd.Series) -> Tuple[pd.Series, pd.Series]:
    series = series.dropna()
    aligned = pd.concat([series, regimes], axis=1, join="inner")
    aligned = aligned.dropna()
    if aligned.shape[1] != 2:
        raise ValueError("series and regimes could not be aligned")
    aligned_series = aligned.iloc[:, 0]
    aligned_regimes = aligned.iloc[:, 1].astype(str)
    return aligned_series, aligned_regimes


def classify_regimes(model_fit: Any) -> pd.Series:
    """Classify each observation to the most likely regime.

    This uses the smoothed marginal probabilities and selects the regime with
    highest posterior probability for each time point.
    """
    probs = get_regime_probabilities(model_fit)
    regime_labels = probs.idxmax(axis=1)
    return regime_labels.rename("regime")


def summarize_regimes(series: pd.Series, regimes: pd.Series) -> pd.DataFrame:
    """Summarize key statistics for each inferred regime.

    The summary contains sample count, mean, standard deviation, volatility,
    and relative weight for each regime.
    """
    series, regimes = _align_series_regimes(series, regimes)

    grouped = series.groupby(regimes)
    summary = grouped.agg(
        count="count",
        mean="mean",
        std="std",
        min="min",
        max="max",
        median="median",
    )
    summary["volatility"] = grouped.std()
    summary["weight"] = grouped.size() / len(series)
    summary = summary.sort_values(by="volatility")
    return summary


def label_regimes_by_volatility(series: pd.Series, regimes: pd.Series) -> pd.Series:
    """Label each regime as low, medium, or high volatility.

    The function computes regime-level standard deviations and assigns labels
    based on the ranked volatility of each regime.
    """
    series, regimes = _align_series_regimes(series, regimes)
    regime_vol = series.groupby(regimes).std()

    if len(regime_vol) == 1:
        labels = {regime_vol.index[0]: "low_volatility"}
    else:
        rank = regime_vol.rank(method="dense").astype(int)
        labels = {}
        max_rank = rank.max()
        for regime, regime_rank in rank.items():
            if regime_rank == 1:
                labels[regime] = "low_volatility"
            elif regime_rank == max_rank:
                labels[regime] = "high_volatility"
            else:
                labels[regime] = "medium_volatility"

    return regimes.map(labels).rename("volatility_label")
