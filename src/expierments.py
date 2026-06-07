"""Experiment utilities: simple train/test splits and model runners.

These convenience routines are intended to speed up experimentation. They are
kept intentionally small; more robust training/evaluation pipelines should
handle edge-cases, cross-validation, and logging.
"""
from typing import Tuple, Any, Dict

import pandas as pd

from src.baselines import fit_arima, fit_time_series_regression, fit_var, fit_garch
from src.evaluation import rmse, mae, directional_accuracy


def train_test_split(series: pd.Series, test_size: float = 0.2) -> Tuple[pd.Series, pd.Series]:
    """Basic chronological train/test split for a univariate series.

    Parameters
    - series: time-indexed pandas Series
    - test_size: fraction of data to reserve for test

    Returns (train, test) as pandas Series.
    """
    series = series.dropna()
    split_idx = int(len(series) * (1 - test_size))

    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    return train, test


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series, model_name: str) -> Dict[str, Any]:
    """Return a small dictionary of evaluation metrics for a forecast."""
    return {
        "model": model_name,
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
    }


def run_arima(series: pd.Series, order: Tuple[int, int, int] = (1, 0, 1), test_size: float = 0.2) -> Tuple[Any, pd.Series, Dict[str, Any]]:
    """Fit ARIMA on the training split and produce a multi-step forecast.

    Returns (fitted_model, forecast_series, results_dict).
    """
    train, test = train_test_split(series, test_size)

    model_fit = fit_arima(train, order=order)
    forecast = model_fit.forecast(steps=len(test))
    forecast.index = test.index

    results = evaluate_forecast(test, forecast, f"ARIMA{order}")
    return model_fit, forecast, results


def run_regression(y: pd.Series, X: pd.DataFrame, test_size: float = 0.2) -> Tuple[Any, pd.Series, Dict[str, Any]]:
    """Run a time-series regression pipeline: split, fit and forecast.

    NOTE: This module keeps the original, small-scale behavior. There is a
    reference to ``train_test_split_`` in the original code which is not
    implemented here — callers should ensure X is split row-wise consistent
    with y (e.g., by using the helper above or a custom splitter).
    """
    data = pd.concat([y, X], axis=1).dropna()

    y_clean = data.iloc[:, 0]
    X_clean = data.iloc[:, 1:]

    y_train, y_test = train_test_split(y_clean, test_size)
    # NOTE: ensure X_train/X_test are split consistently with y_train/y_test
    X_train = X_clean.loc[y_train.index]
    X_test = X_clean.loc[y_test.index]

    model_fit = fit_time_series_regression(y_train, X_train)
    forecast = model_fit.predict(
        pd.concat([pd.Series(1, index=X_test.index, name="const"), X_test], axis=1)
    )

    results = evaluate_forecast(y_test, forecast, "Time Series Regression")
    return model_fit, forecast, results


def run_var_(data: pd.DataFrame, target_col: str, maxlags: int = 5, ic: str = "aic", test_size: float = 0.2) -> Tuple[Any, pd.DataFrame, Dict[str, Any]]:
    """Fit VAR on training data and produce multi-step forecasts for the test set.

    Returns (model_fit, forecast_df, results).
    """
    train, test = train_test_split(data, test_size)

    model_fit = fit_var(train, maxlags=maxlags, ic=ic)
    forecast_values = model_fit.forecast(train.values[-model_fit.k_ar :], steps=len(test))

    forecast_df = pd.DataFrame(
        forecast_values,
        index=test.index,
        columns=data.columns,
    )

    forecast = forecast_df[target_col]
    results = evaluate_forecast(test[target_col], forecast, "VAR")

    return model_fit, forecast_df, results


def run_garch(returns: pd.Series, p: int = 1, q: int = 1, test_size: float = 0.2) -> Tuple[Any, pd.Series, Dict[str, Any]]:
    """Fit GARCH on training returns and forecast volatility for the test set."""
    train, test = train_test_split(returns, test_size)

    model_fit = fit_garch(train, p=p, q=q)

    forecast_result = model_fit.forecast(horizon=len(test), reindex=False)
    variance_forecast = forecast_result.variance.values[-1]
    volatility_forecast = pd.Series(
        variance_forecast ** 0.5, index=test.index, name="forecast_volatility"
    )

    realized_volatility = test.abs() * 100

    results = {
        "model": f"GARCH({p}, {q})",
        "rmse": rmse(realized_volatility, volatility_forecast),
        "mae": mae(realized_volatility, volatility_forecast),
        "directional_accuracy": None,
    }

    return model_fit, volatility_forecast, results