"""Baseline model wrappers for quick experiments.

This module provides small convenience functions that wrap common time-series
model constructions (ARIMA, VAR, OLS time-series regression and GARCH). The
wrappers accept pandas objects and return fitted model results from the
underlying libraries.
"""
from typing import Any, Tuple

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import VAR
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from arch import arch_model


def fit_arima(series: pd.Series, order: Tuple[int, int, int] = (1, 0, 1)) -> Any:
    """Fit an ARIMA model to a univariate series.

    Parameters
    - series: pandas Series of the target variable (time-indexed).
    - order: ARIMA(p, d, q) order tuple.

    Returns
    - Fitted ARIMA results object from statsmodels.
    """
    series = series.dropna()
    model = ARIMA(series, order=order)
    return model.fit()


def fit_time_series_regression(y: pd.Series, X: pd.DataFrame) -> Any:
    """Fit a simple time-series OLS regression with constant.

    Parameters
    - y: target series
    - X: regressors DataFrame (aligned with y)

    Returns
    - Fitted OLS results object from statsmodels.
    """
    data = pd.concat([y, X], axis=1).dropna()
    y_clean = data.iloc[:, 0]
    X_clean = add_constant(data.iloc[:, 1:])
    model = OLS(y_clean, X_clean)
    return model.fit()


def fit_var(data: pd.DataFrame, maxlags: int = 5, ic: str = "aic") -> Any:
    """Fit a VAR model to a multivariate time-series DataFrame.

    Parameters
    - data: pandas DataFrame with each column being a variable.
    - maxlags: maximum lag order to consider when fitting.
    - ic: information criterion for lag selection.

    Returns
    - Fitted VARResults object from statsmodels.
    """
    data = data.dropna()
    model = VAR(data)
    return model.fit(maxlags=maxlags, ic=ic)


def fit_garch(returns: pd.Series, p: int = 1, q: int = 1, mean: str = "constant", vol: str = "garch", dist: str = "normal") -> Any:
    """Fit a GARCH(p, q) model to returns using the `arch` package.

    Parameters
    - returns: return series (will be scaled by 100 internally to match arch conventions).
    - p, q: GARCH orders.
    - mean, vol, dist: model specification forwarded to ``arch_model``.

    Returns
    - Fitted arch model results object.
    """
    returns = returns.dropna() * 100
    model = arch_model(
        returns,
        mean=mean,
        vol=vol,
        p=p,
        q=q,
        dist=dist,
        rescale=False,
    )
    return model.fit(disp="off")
