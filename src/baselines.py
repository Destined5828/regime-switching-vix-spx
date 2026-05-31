import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import VAR
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
from arch import arch_model

def fit_arima(series, order=(1, 0, 1)):
    series = series.dropna()
    model = ARIMA(series, order=order)
    return model.fit()

def fit_time_series_regression(y, X):
    data = pd.concat([y, X], axis=1).dropna()
    y_clean = data.iloc[:, 0]
    X_clean = add_constant(data.iloc[:, 1:])
    model = OLS(y_clean, X_clean)
    return model.fit()

def fit_var(data, maxlags=5, ic='aic'):
    data = data.dropna()
    model = VAR(data)
    return model.fit(maxlags=maxlags, ic=ic)

def fit_garch(returns, p=1, q=1, mean='constant', vol='garch', dist='normal'):
    returns = returns.dropna() * 100
    model = arch_model(
        returns,
        mean=mean,
        vol=vol,
        p=p,
        q=q,
        dist=dist,
        rescale=False
    )
    return model.fit(disp='off')
