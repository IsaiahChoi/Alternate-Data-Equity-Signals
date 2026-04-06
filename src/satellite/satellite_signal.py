"""
src/satellite/satellite_signal.py
===================================
Signal construction from satellite-derived (simulated) vehicle count data.

Provides three signal variants:

1. Year-over-year (YoY) weekly change — removes seasonality.
2. Smoothed momentum: rolling average of the YoY change.
3. Monthly resampled version suitable for IC testing against monthly prices.
"""

from __future__ import annotations

import pandas as pd


# ---------------------------------------------------------------------------
# Year-over-year change
# ---------------------------------------------------------------------------

def compute_traffic_yoy(traffic_df: pd.DataFrame) -> pd.DataFrame:
    """Compute year-over-year weekly change in satellite vehicle counts.

    YoY removes the strong seasonal pattern in foot traffic
    (e.g., holiday spikes) and highlights structural changes in store
    productivity.

    The 52-week lag is used instead of a calendar-year comparison to
    maintain weekly frequency alignment.

    Args:
        traffic_df: pd.DataFrame (weekly DatetimeIndex, columns = tickers)
            of vehicle counts, as returned by
            :func:`~src.satellite.simulate_traffic.simulate_satellite_traffic`.

    Returns:
        pd.DataFrame of the same shape as *traffic_df*, containing the
        fractional YoY change::

            yoy(t) = traffic(t) / traffic(t - 52 weeks) - 1

        First 52 rows will be NaN.
    """
    yoy = traffic_df / traffic_df.shift(52) - 1
    yoy.index.name = "week_end"
    return yoy


# ---------------------------------------------------------------------------
# Traffic momentum (smoothed YoY)
# ---------------------------------------------------------------------------

def compute_traffic_momentum(
    traffic_df: pd.DataFrame,
    window: int = 4,
) -> pd.DataFrame:
    """Compute rolling mean of the YoY traffic change (momentum signal).

    Averaging YoY values over a trailing window reduces noise and mimics
    how practitioners use satellite data — looking for sustained changes
    rather than single-week spikes.

    Args:
        traffic_df: pd.DataFrame of vehicle counts (weekly, tickers as columns).
        window: Number of weeks to use in the rolling average. Defaults to 4.

    Returns:
        pd.DataFrame of smoothed YoY momentum, same shape as *traffic_df*.
        First ``52 + window - 1`` rows will be NaN due to YoY and
        rolling lag.
    """
    yoy = compute_traffic_yoy(traffic_df)
    momentum = yoy.rolling(window=window, min_periods=max(1, window // 2)).mean()
    momentum.index.name = "week_end"
    return momentum


# ---------------------------------------------------------------------------
# Monthly resampling for signal testing
# ---------------------------------------------------------------------------

def traffic_to_monthly_signal(
    traffic_signal: pd.DataFrame,
    agg: str = "last",
) -> pd.DataFrame:
    """Resample a weekly traffic signal to monthly frequency.

    Signal testing via IC requires the signal and forward returns to share
    a common frequency. Since prices are daily and forward returns are often
    measured monthly, we resample the weekly signal to month-end.

    No look-ahead: for each month-end date, we use the last available
    *completed* weekly signal within that month.

    Args:
        traffic_signal: pd.DataFrame (weekly, tickers as columns) of signal
            values (e.g., YoY change or momentum).
        agg: Aggregation method for resampling. ``'last'`` (default) takes
            the last observation of the month, which is the most recent
            known value. Use ``'mean'`` for a monthly average.

    Returns:
        pd.DataFrame with month-end DatetimeIndex (``'ME'`` frequency),
        columns = tickers, containing the resampled signal.
    """
    if agg == "last":
        monthly = traffic_signal.resample("ME").last()
    elif agg == "mean":
        monthly = traffic_signal.resample("ME").mean()
    else:
        raise ValueError(f"Unknown aggregation method: {agg!r}. Use 'last' or 'mean'.")

    monthly.index.name = "month_end"
    return monthly


# ---------------------------------------------------------------------------
# Revenue correlation helper
# ---------------------------------------------------------------------------

def correlate_traffic_with_revenue(
    traffic_df: pd.DataFrame,
    revenue_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute rolling correlation between monthly traffic and quarterly revenue.

    Useful for validating that the simulated traffic signal is actually
    correlated with fundamentals.

    Args:
        traffic_df: Weekly traffic DataFrame (will be resampled to quarterly).
        revenue_df: Quarterly revenue DataFrame (quarter-end dates, tickers).

    Returns:
        pd.DataFrame of Pearson correlation by ticker (single-row summary).
    """
    # Resample traffic to quarterly
    traffic_quarterly = traffic_df.resample("QE").mean()

    # Align on common index and tickers
    common_idx = traffic_quarterly.index.intersection(revenue_df.index)
    common_cols = traffic_quarterly.columns.intersection(revenue_df.columns)

    if len(common_idx) == 0 or len(common_cols) == 0:
        return pd.DataFrame()

    tq = traffic_quarterly.loc[common_idx, common_cols]
    rev = revenue_df.loc[common_idx, common_cols]

    corr_values = {
        ticker: tq[ticker].corr(rev[ticker]) for ticker in common_cols
    }
    return pd.DataFrame(corr_values, index=["correlation"])
