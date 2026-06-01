import pandas as pd

from src.baselines import fit_arima, fit_time_series_regression, fit_var, fit_garch
from src.evaluation import rmse, mae, directional_accuracy

def train_test_split(series, test_size=0.2):
    series = series.dropna()
    split_idx = int(len(series) * (1 - test_size))

    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    return train, test

def evaluate_forecast(y_true, y_pred, model_name):
    return {
        "model": model_name,
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
    }

def run_arima(series, order=(1, 0, 1), test_size=0.2):
    train, test = train_test_split(series, test_size)

    model_fit = fit_arima(train, order=order)
    forecast = model_fit.forecast(steps=len(test))
    forecast.index = test.index

    results = evaluate_forecast(test, forecast, f"ARIMA{order}")
    return model_fit, forecast, results


def run_regression(y, X, test_size=0.2):
    data = pd.concat([y, X], axis=1).dropna()

    y_clean = data.iloc[:, 0]
    X_clean = data.iloc[:, 1:]

    y_train, y_test = train_test_split(y_clean, test_size)
    X_train, X_test = train_test_split_(X_clean, test_size)

    model_fit = fit_time_series_regression(y_train, X_train)
    forecast = model_fit.predict(
        pd.concat([pd.Series(1, index=X_test.index, name="const"), X_test], axis=1)
    )

    results = evaluate_forecast(y_test, forecast, "Time Series Regression")
    return model_fit, forecast, results

def run_var_(data, target_col, maxlags=5, ic="aic", test_size=0.2):
    train, test = train_test_split(data, test_size)

    model_fit = fit_var(train, maxlags=maxlags, ic=ic)
    forecast_values = model_fit.forecast(train.values[-model_fit.k_ar:], steps=len(test))

    forecast_df = pd.DataFrame(
        forecast_values,
        index=test.index,
        columns=data.columns,
    )

    forecast = forecast_df[target_col]
    results = evaluate_forecast(test[target_col], forecast, "VAR")

    return model_fit, forecast_df, results

def run_garch(returns, p=1, q=1, test_size=0.2):
    train, test = train_test_split(returns, test_size)

    model_fit = fit_garch(train, p=p, q=q)

    forecast_result = model_fit.forecast(horizon=len(test), reindex=False)
    variance_forecast = forecast_result.variance.values[-1]
    volatility_forecast = pd.Series(
        variance_forecast ** 0.5,
        index=test.index,
        name="forecast_volatility",
    )

    realized_volatility = test.abs() * 100

    results = {
        "model": f"GARCH({p}, {q})",
        "rmse": rmse(realized_volatility, volatility_forecast),
        "mae": mae(realized_volatility, volatility_forecast),
        "directional_accuracy": None,
    }

    return model_fit, volatility_forecast, results