import pandas as pd

from src.baselines import fit_arima
from src.evaluation import rmse, mae, directional_accuracy

def train_test_split(series, test_size=0.2):
    series = series.dropna()
    split_idx = int(len(series) * (1 - test_size))

    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    return train, test

def run_arima(series, order=(1, 0, 1), test_size=0.2):
    train, test = train_test_split(series, test_size=test_size)

    model_fit = fit_arima(train, order=order)

    forecast = model_fit.forecast(steps=len(test))
    forecast.index = test.index

    results = {
        'model': f"ARIMA{order}",
        'rmse': rmse(test, forecast),
        'mae': mae(test, forecast),
        'directional_accuracy': directional_accuracy(test, forecast),
    }

    return model_fit, forecast, results