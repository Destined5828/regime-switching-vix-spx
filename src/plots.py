"""Plotting utilities for time-series forecasting and regime analysis.

All functions return a Matplotlib ``(fig, ax)`` pair and do not call ``plt.show()``,
so they are reusable in notebooks and scripts.
"""
from typing import Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SeriesLike = Union[pd.Series, pd.DataFrame]


def plot_series(series: SeriesLike, title: str = "Series", ylabel: str = "") -> Tuple[plt.Figure, plt.Axes]:
	"""Plot one or multiple time series.

	Parameters
	- series: ``pd.Series`` or ``pd.DataFrame``. If DataFrame, each column is plotted.
	- title: Plot title.
	- ylabel: Y-axis label.

	Returns
	- (fig, ax): Matplotlib figure and axes objects.
	"""
	fig, ax = plt.subplots(figsize=(10, 4))
	if isinstance(series, pd.DataFrame):
		series.plot(ax=ax)
	else:
		ax.plot(series.index, series.values, label=series.name if hasattr(series, "name") else None)
	ax.set_title(title)
	ax.set_ylabel(ylabel)
	ax.grid(True, linestyle="--", alpha=0.4)
	return fig, ax


def plot_forecast_vs_actual(actual: pd.Series, forecast: pd.Series, title: str = "Forecast vs Actual") -> Tuple[plt.Figure, plt.Axes]:
	"""Plot actual values and forecast on the same axes.

	Both inputs should be pandas Series with datetime or numeric indices. The function
	aligns the two series on their union of indices and plots them.
	"""
	actual = actual.dropna()
	forecast = forecast.dropna()
	# Align on union of indices for plotting
	idx = actual.index.union(forecast.index)
	a = actual.reindex(idx)
	f = forecast.reindex(idx)

	fig, ax = plt.subplots(figsize=(10, 4))
	ax.plot(a.index, a.values, label="Actual", color="black")
	ax.plot(f.index, f.values, label="Forecast", color="C1", linestyle="--")
	ax.set_title(title)
	ax.legend()
	ax.grid(True, linestyle="--", alpha=0.4)
	return fig, ax


def plot_residuals(residuals: pd.Series, title: str = "Residuals") -> Tuple[plt.Figure, plt.Axes]:
	"""Plot residuals as a time series and histogram (overlayed in twin axes).

	Returns the main figure and the primary axes (time series). Histogram is drawn
	on a secondary y-axis so both views are available from the returned figure.
	"""
	residuals = residuals.dropna()
	fig, ax = plt.subplots(figsize=(10, 4))
	ax.plot(residuals.index, residuals.values, label="Residuals")
	ax.axhline(0, color="k", linewidth=0.8, alpha=0.7)
	ax.set_title(title)
	ax.set_ylabel("Residual")
	ax.grid(True, linestyle="--", alpha=0.4)

	ax2 = ax.twinx()
	ax2.hist(residuals.values, bins=30, color="C1", alpha=0.3, density=True)
	ax2.set_ylabel("Density")
	return fig, ax


def plot_regime_probabilities(probabilities: pd.DataFrame) -> Tuple[plt.Figure, plt.Axes]:
	"""Plot regime probabilities as a stacked area plot.

	Parameters
	- probabilities: DataFrame where columns are regime names (or integers) and rows are timestamps.

	Returns
	- (fig, ax): Matplotlib objects for further customization.
	"""
	if not isinstance(probabilities, pd.DataFrame):
		raise TypeError("probabilities must be a pandas DataFrame with regime columns")

	fig, ax = plt.subplots(figsize=(10, 3))
	x = probabilities.index
	ys = [probabilities[col].values for col in probabilities.columns]
	ax.stackplot(x, *ys, labels=[str(c) for c in probabilities.columns], alpha=0.9)
	ax.set_ylim(0, 1)
	ax.set_title("Regime Probabilities")
	ax.legend(loc="upper right")
	ax.set_ylabel("Probability")
	ax.grid(False)
	return fig, ax


def plot_regime_shaded_series(series: pd.Series, regimes: pd.Series, title: str = "Series with Regimes") -> Tuple[plt.Figure, plt.Axes]:
	"""Plot a time series and shade background regions according to regime labels.

	Parameters
	- series: time-indexed pd.Series
	- regimes: time-indexed pd.Series of discrete regime labels (ints or strings)

	The function finds contiguous segments with the same regime value and shades them
	with alternating alpha for visibility.
	"""
	s = series.dropna()
	r = regimes.reindex(s.index).ffill()

	fig, ax = plt.subplots(figsize=(10, 4))
	ax.plot(s.index, s.values, color="black")
	ax.set_title(title)
	ax.set_ylabel(series.name if series.name else "Value")

	# find contiguous segments
	prev = None
	start = None
	for idx, val in zip(r.index, r.values):
		if prev is None:
			prev = val
			start = idx
			continue
		if val != prev:
			ax.axvspan(start, idx, alpha=0.08, color="C0")
			start = idx
			prev = val
	# shade last segment
	if start is not None and start != r.index[-1]:
		ax.axvspan(start, r.index[-1], alpha=0.08, color="C0")

	# annotate regime labels at segment centers
	unique_segments = []
	prev = r.iloc[0]
	seg_start = r.index[0]
	for t, val in zip(r.index[1:], r.values[1:]):
		if val != prev:
			seg_end = t
			unique_segments.append((seg_start, seg_end, prev))
			seg_start = t
			prev = val
	unique_segments.append((seg_start, r.index[-1], prev))
	for st, ed, lab in unique_segments:
		mid = st + (ed - st) / 2
		ax.text(mid, ax.get_ylim()[1], str(lab), ha="center", va="top", fontsize=8, alpha=0.6)

	ax.grid(True, linestyle="--", alpha=0.4)
	return fig, ax

