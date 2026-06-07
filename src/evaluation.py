"""Evaluation metrics for forecasts.

Simple, common metrics used to evaluate point forecasts. Functions accept
array-like or pandas Series inputs and will align inputs by index where
possible to ensure correct element-wise comparisons.
"""
from typing import Union, Tuple

import numpy as np
import pandas as pd


ArrayLike = Union[pd.Series, np.ndarray, list]


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error between true and predicted values."""
    y_true, y_pred = _align(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error between true and predicted values."""
    y_true, y_pred = _align(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def directional_accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Fraction of times the predicted and true values have the same sign."""
    y_true, y_pred = _align(y_true, y_pred)
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def _align(y_true: ArrayLike, y_pred: ArrayLike) -> Tuple[pd.Series, pd.Series]:
    """Align two series/arrays by index (if pandas) or element-wise otherwise.

    Returns two pandas Series (true, pred) with NaNs dropped so metrics compute
    on overlapping observations only.
    """
    data = pd.concat(
        [
            pd.Series(y_true, name="true"),
            pd.Series(y_pred, name="pred"),
        ],
        axis=1,
    ).dropna()

    return data["true"], data["pred"]