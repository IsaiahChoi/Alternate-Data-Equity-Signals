"""
src/common/analytics.py
========================
Performance analytics and visualization utilities shared across all case
studies.

All plot functions return Matplotlib Figure objects so they can be rendered
inline in Jupyter notebooks or saved to disk.
"""

from __future__ import annotations

from typing import Dict, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Plotting style defaults
# ---------------------------------------------------------------------------
_STYLE = "seaborn-v0_8-darkgrid"
_PALETTE = "tab10"
_FIGSIZE_WIDE = (14, 5)
_FIGSIZE_SQUARE = (9, 7)


def _apply_style() -> None:
    """Apply a consistent Matplotlib style."""
    try:
        plt.style.use(_STYLE)
    except OSError:
        plt.style.use("ggplot")
    sns.set_palette(_PALETTE)


# ---------------------------------------------------------------------------
# Performance statistics
# ---------------------------------------------------------------------------

def performance_stats(returns: pd.Series, periods_per_year: int = 252) -> Dict[str, float]:
    """Compute standard performance statistics for a daily return series.

    Args:
        returns: pd.Series of daily portfolio returns (e.g., long-short
            strategy returns). NaN values are dropped automatically.
        periods_per_year: Number of trading periods per year; 252 for
            daily equity returns.

    Returns:
        Dictionary containing:

        - ``annualized_return``: Compound annualized return.
        - ``annualized_vol``: Annualized volatility (std of daily returns).
        - ``sharpe_ratio``: Annualized Sharpe ratio (assumes 0% risk-free).
        - ``max_drawdown``: Maximum peak-to-trough drawdown.
        - ``calmar_ratio``: Annualized return / |max_drawdown|.
        - ``hit_rate``: Fraction of days with positive return.
        - ``skewness``: Skewness of the return distribution.
        - ``kurtosis``: Excess kurtosis of the return distribution.
        - ``n_days``: Number of observations.
    """
    clean = returns.dropna()
    if len(clean) == 0:
        return {k: np.nan for k in [
            "annualized_return", "annualized_vol", "sharpe_ratio",
            "max_drawdown", "calmar_ratio", "hit_rate", "skewness", "kurtosis", "n_days",
        ]}

    # Annualized return via geometric compounding
    total_return = (1 + clean).prod()
    n_years = len(clean) / periods_per_year
    ann_return = float(total_return ** (1 / n_years) - 1) if n_years > 0 else np.nan

    ann_vol = float(clean.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    # Maximum drawdown
    cum = (1 + clean).cumprod()
    rolling_max = cum.cummax()
    drawdowns = cum / rolling_max - 1
    max_dd = float(drawdowns.min())

    calmar = ann_return / abs(max_dd) if max_dd != 0 else np.nan
    hit_rate = float((clean > 0).mean())

    return {
        "annualized_return": round(ann_return, 6),
        "annualized_vol": round(ann_vol, 6),
        "sharpe_ratio": round(sharpe, 4) if not np.isnan(sharpe) else np.nan,
        "max_drawdown": round(max_dd, 6),
        "calmar_ratio": round(calmar, 4) if not np.isnan(calmar) else np.nan,
        "hit_rate": round(hit_rate, 4),
        "skewness": round(float(clean.skew()), 4),
        "kurtosis": round(float(clean.kurt()), 4),
        "n_days": int(len(clean)),
    }


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute the drawdown series from a daily return series.

    Args:
        returns: pd.Series of daily returns.

    Returns:
        pd.Series of drawdowns (0 = at high-water mark, negative values
        indicate loss from peak).
    """
    cum = (1 + returns.dropna()).cumprod()
    return cum / cum.cummax() - 1


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_cumulative(
    returns_dict: Dict[str, pd.Series],
    title: str = "Cumulative Returns",
    figsize: tuple = _FIGSIZE_WIDE,
) -> plt.Figure:
    """Plot multi-line cumulative return chart.

    Args:
        returns_dict: Dict mapping strategy name → daily return pd.Series.
        title: Figure title.
        figsize: Figure size as (width, height) in inches.

    Returns:
        Matplotlib Figure object.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize)

    for name, ret in returns_dict.items():
        clean = ret.dropna()
        if len(clean) == 0:
            continue
        cum = (1 + clean).cumprod() - 1
        ax.plot(cum.index, cum.values * 100, label=name, linewidth=1.5)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (%)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlim(left=min(r.dropna().index.min() for r in returns_dict.values() if len(r.dropna()) > 0))
    fig.tight_layout()
    return fig


def plot_ic_timeseries(
    ic_series: pd.Series,
    title: str = "IC Time Series",
    rolling_window: int = 6,
    figsize: tuple = _FIGSIZE_WIDE,
) -> plt.Figure:
    """Plot IC over time with a rolling mean overlay.

    Args:
        ic_series: pd.Series of Spearman ICs as returned by
            :func:`~src.common.signal_tester.compute_ic`.
        title: Figure title.
        rolling_window: Window length for rolling mean line.
        figsize: Figure size as (width, height) in inches.

    Returns:
        Matplotlib Figure object.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize)

    ax.bar(
        ic_series.index,
        ic_series.values,
        width=20,
        color=ic_series.apply(lambda x: "#2ecc71" if x >= 0 else "#e74c3c"),
        alpha=0.6,
        label="IC",
    )

    rolling_mean = ic_series.rolling(rolling_window, min_periods=1).mean()
    ax.plot(rolling_mean.index, rolling_mean.values, color="#2c3e50", linewidth=2,
            label=f"{rolling_window}-period rolling mean")

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    mean_ic = ic_series.mean()
    ax.axhline(mean_ic, color="#8e44ad", linewidth=1.2, linestyle=":",
               label=f"Mean IC = {mean_ic:.3f}")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Spearman IC")
    ax.set_ylim(-1, 1)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


def plot_quantile_returns(
    quantile_returns_df: pd.DataFrame,
    title: str = "Average Return by Signal Quantile",
    figsize: tuple = (9, 5),
) -> plt.Figure:
    """Bar chart of mean return by signal quantile.

    Args:
        quantile_returns_df: pd.DataFrame as returned by
            :func:`~src.common.signal_tester.quantile_backtest`.
            Columns should be ``Q1``, ``Q2``, …, ``Qn``.
        title: Figure title.
        figsize: Figure size as (width, height) in inches.

    Returns:
        Matplotlib Figure object.
    """
    _apply_style()
    mean_returns = quantile_returns_df.mean() * 100  # convert to %

    fig, ax = plt.subplots(figsize=figsize)
    colors = sns.color_palette("RdYlGn", len(mean_returns))
    bars = ax.bar(mean_returns.index, mean_returns.values, color=colors, edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars, mean_returns.values):
        ypos = bar.get_height() + 0.005 if val >= 0 else bar.get_height() - 0.015
        ax.text(bar.get_x() + bar.get_width() / 2, ypos, f"{val:.2f}%",
                ha="center", va="bottom", fontsize=9)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Signal Quantile (Q1 = Lowest Signal)")
    ax.set_ylabel("Average Forward Return (%)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f%%"))
    fig.tight_layout()
    return fig


def plot_event_study(
    event_df: pd.DataFrame,
    title: str = "Event Study: Cumulative Return Around Earnings",
    figsize: tuple = (10, 5),
) -> plt.Figure:
    """Plot event-study cumulative return paths.

    Args:
        event_df: pd.DataFrame as returned by
            :func:`~src.common.signal_tester.event_study_around_earnings`.
            Index = relative day, columns include ``high_signal``,
            ``low_signal``, ``spread``.
        title: Figure title.
        figsize: Figure size as (width, height) in inches.

    Returns:
        Matplotlib Figure object.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize)

    for col, lbl, color in [
        ("high_signal", "High Signal", "#27ae60"),
        ("low_signal", "Low Signal", "#e74c3c"),
        ("spread", "Spread (High − Low)", "#2980b9"),
    ]:
        if col in event_df.columns:
            vals = event_df[col].dropna() * 100
            ax.plot(vals.index, vals.values, label=lbl, linewidth=2, color=color)

    ax.axvline(0, color="black", linewidth=1.0, linestyle="--", label="Earnings Date")
    ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Days Relative to Earnings")
    ax.set_ylabel("Cumulative Abnormal Return (%)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(
    corr_df: pd.DataFrame,
    title: str = "Signal Correlation Matrix",
    figsize: tuple = _FIGSIZE_SQUARE,
) -> plt.Figure:
    """Plot a correlation heatmap.

    Args:
        corr_df: pd.DataFrame correlation matrix (n × n).
        title: Figure title.
        figsize: Figure size as (width, height) in inches.

    Returns:
        Matplotlib Figure object.
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    mask = np.zeros_like(corr_df.values, dtype=bool)
    np.fill_diagonal(mask, True)
    sns.heatmap(
        corr_df,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        mask=mask,
        annot_kws={"size": 10},
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def summary_table(stats_dict: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Format a comparison table from multiple strategies' performance stats.

    Args:
        stats_dict: Dict mapping strategy name → dict of stats as returned
            by :func:`performance_stats`.

    Returns:
        pd.DataFrame (strategies as rows, metrics as columns).
    """
    return pd.DataFrame(stats_dict).T.round(4)
