import numpy as np
import pandas as pd

def rmse(y_true, y_pred):
    y_true, y_pred = _align(y_true, y_pred)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae(y_true, y_pred):
    y_true, y_pred = _align(y_true, y_pred)
    return np.mean(np.abs(y_true - y_pred))

def directional_accuracy(y_true, y_pred):
    y_true, y_pred = _align(y_true, y_pred)
    return np.mean(np.sign(y_true) == np.sign(y_pred))


def _align(y_true, y_pred):
    data = pd.concat(
        [
            pd.Series(y_true, name="true"),
            pd.Series(y_pred, name="pred"),
        ],
        axis=1,
    ).dropna()

    return data["true"], data["pred"]