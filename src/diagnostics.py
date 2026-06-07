"""Residual and time-series diagnostics for forecasting models.

Provides ACF/PACF plotting, residual distribution and QQ plots, residuals-over-time,
Ljung-Box test and a small summarizer. All plotting functions return (fig, ax)
and do not call ``plt.show()`` so they are notebook-friendly.
"""
from typing import Tuple, Union, Dict, Any, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox


SeriesLike = Union[pd.Series, np.ndarray]


def plot_acf_pacf(series: SeriesLike, lags: int = 40) -> Tuple[plt.Figure, np.ndarray]:
    """Plot ACF and PACF side-by-side up to ``lags``.

    Returns the matplotlib figure and a NumPy array of axes [ax_acf, ax_pacf].
    """
    s = pd.Series(series).dropna()
    n = len(s)
    acf_vals = acf(s, nlags=lags, fft=True, missing="conservative")
    pacf_vals = pacf(s, nlags=lags)

    conf = 1.96 / np.sqrt(n)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax_acf, ax_pacf = axes

    # ACF stem
    ax_acf.stem(range(len(acf_vals)), acf_vals, basefmt=" ")
    ax_acf.axhline(conf, linestyle="--", color="grey")
    ax_acf.axhline(-conf, linestyle="--", color="grey")
    ax_acf.set_title("ACF")
    ax_acf.set_xlim(0, lags)

    # PACF stem
    ax_pacf.stem(range(len(pacf_vals)), pacf_vals, basefmt=" ")
    ax_pacf.axhline(conf, linestyle="--", color="grey")
    ax_pacf.axhline(-conf, linestyle="--", color="grey")
    ax_pacf.set_title("PACF")
    ax_pacf.set_xlim(0, lags)

    fig.tight_layout()
    return fig, axes


def plot_residual_distribution(residuals: SeriesLike) -> Tuple[plt.Figure, plt.Axes]:
    """Histogram of residuals with overlaid normal PDF using sample mean/std."""
    r = pd.Series(residuals).dropna()
    mu, sigma = r.mean(), r.std()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(r.values, bins=30, density=True, alpha=0.6, color="C0")
    x = np.linspace(r.min(), r.max(), 200)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), color="k", linestyle="--", label="Normal PDF")
    ax.set_title("Residual Distribution")
    ax.legend()
    return fig, ax


def plot_qq(residuals: SeriesLike) -> Tuple[plt.Figure, plt.Axes]:
    """Normal QQ-plot using scipy's probplot."""
    r = pd.Series(residuals).dropna()
    qq = stats.probplot(r.values, dist="norm")

    fig, ax = plt.subplots(figsize=(6, 6))
    osm, osr = qq[0]
    ax.scatter(osm, osr, s=10)
    slope, intercept = qq[1][0], qq[1][1]
    ax.plot(osm, intercept + slope * osm, color="r", lw=1)
    ax.set_title("QQ Plot")
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Ordered Values")
    return fig, ax


def plot_residuals_vs_time(residuals: SeriesLike) -> Tuple[plt.Figure, plt.Axes]:
    """Plot residuals over time (index preserved if pandas Series provided)."""
    if isinstance(residuals, (pd.Series, pd.DataFrame)):
        idx = residuals.index
        vals = residuals.values.ravel()
    else:
        idx = np.arange(len(residuals))
        vals = np.asarray(residuals)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(idx, vals, marker=".", linestyle="-")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Residuals over Time")
    ax.set_ylabel("Residual")
    ax.grid(True, linestyle="--", alpha=0.4)
    return fig, ax


def ljung_box_test(residuals: SeriesLike, lags: int = None) -> Tuple[pd.DataFrame, plt.Figure]:
    """Perform Ljung-Box test on residuals and plot p-values across lags.

    Returns a DataFrame with test statistics and p-values and a figure (p-values vs lag).
    """
    r = pd.Series(residuals).dropna()
    n = len(r)
    max_lag = lags or min(40, max(1, n // 5))
    lb = acorr_ljungbox(r, lags=range(1, max_lag + 1), return_df=True)

    # plot p-values
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(lb.index, lb["lb_pvalue"], marker="o")
    ax.axhline(0.05, color="red", linestyle="--", label="alpha=0.05")
    ax.set_xlabel("Lag")
    ax.set_ylabel("p-value")
    ax.set_title("Ljung-Box p-values by lag")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    return lb, fig


def summarize_residuals(residuals: SeriesLike) -> Tuple[Dict[str, Any], List[plt.Figure]]:
    """Compute summary statistics for residuals and produce key diagnostic figures.

    Returns a tuple of (summary_dict, [fig_hist, fig_qq, fig_acf_pacf, fig_lb]).
    """
    r = pd.Series(residuals).dropna()
    summary: Dict[str, Any] = {}
    summary["n"] = int(r.shape[0])
    summary["mean"] = float(r.mean())
    summary["std"] = float(r.std())
    summary["skew"] = float(stats.skew(r.values))
    summary["kurtosis"] = float(stats.kurtosis(r.values, fisher=True))
    jb = stats.jarque_bera(r.values)
    summary["jarque_bera"] = {"stat": float(jb.statistic), "pvalue": float(jb.pvalue)}

    fig_hist, _ = plot_residual_distribution(r)
    fig_qq, _ = plot_qq(r)
    fig_acf_pacf, _ = plot_acf_pacf(r)
    lb_df, fig_lb = ljung_box_test(r)
    summary["ljung_box"] = lb_df

    figs = [fig_hist, fig_qq, fig_acf_pacf, fig_lb]
    return summary, figs
