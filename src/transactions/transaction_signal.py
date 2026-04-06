"""
src/transactions/transaction_signal.py
=======================================
Signal construction and revenue nowcasting from credit-card spend data.

Provides three signal types:

1. Year-over-year monthly spend change (removes seasonality).
2. Spend surprise vs. trailing distribution (Z-score).
3. Revenue nowcast using a simple linear model trained on historical
   spend-to-revenue relationships.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Year-over-year spend change
# ---------------------------------------------------------------------------

def compute_spend_yoy(spend_df: pd.DataFrame) -> pd.DataFrame:
    """Compute year-over-year monthly change in credit-card spend.

    YoY comparison removes the strong seasonal pattern in consumer spending
    and highlights structural shifts in company revenue trajectories.

    Args:
        spend_df: pd.DataFrame (monthly DatetimeIndex, columns = tickers)
            as returned by
            :func:`~src.transactions.simulate_transactions.simulate_card_spend`.

    Returns:
        pd.DataFrame of the same shape, containing fractional YoY change::

            yoy(t) = spend(t) / spend(t - 12 months) - 1

        First 12 rows will be NaN.
    """
    yoy = spend_df / spend_df.shift(12) - 1
    yoy.index.name = "month_end"
    return yoy


# ---------------------------------------------------------------------------
# Spend surprise (Z-score)
# ---------------------------------------------------------------------------

def compute_spend_surprise(
    spend_df: pd.DataFrame,
    trailing_months: int = 12,
) -> pd.DataFrame:
    """Compute a Z-score spend surprise vs. trailing distribution.

    For each month *t* and ticker, computes::

        surprise(t) = (spend(t) - mean(t-trailing_months : t-1))
                      / std(t-trailing_months : t-1)

    No look-ahead: only uses data prior to month *t*.

    Args:
        spend_df: Monthly spend DataFrame (tickers as columns).
        trailing_months: Number of prior months used for the rolling
            mean and standard deviation. Defaults to 12.

    Returns:
        pd.DataFrame of same shape containing standardized spend surprises.
        First ``trailing_months`` rows will be NaN.
    """
    roll_mean = spend_df.shift(1).rolling(window=trailing_months, min_periods=6).mean()
    roll_std = spend_df.shift(1).rolling(window=trailing_months, min_periods=6).std(ddof=1)

    surprise = (spend_df - roll_mean) / roll_std.replace(0, np.nan)
    surprise.index.name = "month_end"
    return surprise


# ---------------------------------------------------------------------------
# Revenue nowcast
# ---------------------------------------------------------------------------

def _get_quarter_label(dt: pd.Timestamp) -> tuple[int, int]:
    """Return (year, quarter) for a given date."""
    return dt.year, dt.quarter


def compute_revenue_nowcast(
    spend_df: pd.DataFrame,
    revenue_df: pd.DataFrame,
    training_quarters: int = 8,
) -> pd.DataFrame:
    """Nowcast quarterly revenue using the first two months of spend data.

    For each quarter, uses spend data from the first two months of the
    quarter to predict total quarterly revenue via a simple OLS regression
    trained on the trailing ``training_quarters`` completed quarters.

    No look-ahead: the model is fitted only on completed quarters prior
    to the current quarter.

    ``nowcast_surprise = predicted_revenue - naive_consensus``

    where ``naive_consensus`` is the trailing mean of realized revenue.

    Args:
        spend_df: Monthly aggregated card spend DataFrame (month-end index,
            tickers as columns).
        revenue_df: Quarterly revenue DataFrame as returned by
            :func:`~src.common.data_loader.fetch_quarterly_revenue`
            (quarter-end index, tickers as columns).
        training_quarters: Number of trailing quarters used to train the
            regression model.

    Returns:
        pd.DataFrame indexed by quarter-end date, columns = tickers,
        values = nowcast surprise (predicted revenue − naive consensus).
        Quarters with insufficient history are NaN.
    """
    common_tickers = spend_df.columns.intersection(revenue_df.columns)

    all_results: dict[str, pd.Series] = {}

    for ticker in common_tickers:
        rev = revenue_df[ticker].dropna().sort_index()
        spend = spend_df[ticker].dropna().sort_index()

        if len(rev) < training_quarters + 1:
            all_results[ticker] = pd.Series(dtype=float)
            continue

        quarterly_rows: list[dict] = []

        # Build a table of (quarter-end, avg_first_two_months_spend, actual_revenue)
        for qend in rev.index:
            y, q = _get_quarter_label(qend)
            q_start = pd.Timestamp(y, (q - 1) * 3 + 1, 1)
            # First two months of the quarter
            m1 = q_start
            m2 = q_start + pd.offsets.MonthEnd(1)
            month_range = [m1 + pd.offsets.MonthEnd(0), m2 + pd.offsets.MonthEnd(0)]

            month_spend = spend.reindex(month_range, method="nearest", tolerance=pd.Timedelta("10D"))
            if month_spend.notna().sum() < 1:
                continue

            avg_spend = month_spend.mean()
            quarterly_rows.append({
                "quarter_end": qend,
                "avg_spend_2m": avg_spend,
                "actual_revenue": rev[qend],
            })

        if len(quarterly_rows) < training_quarters + 1:
            all_results[ticker] = pd.Series(dtype=float)
            continue

        qdf = pd.DataFrame(quarterly_rows).set_index("quarter_end").sort_index()

        nowcast_surprises: dict[pd.Timestamp, float] = {}

        for i in range(training_quarters, len(qdf)):
            train = qdf.iloc[i - training_quarters : i]
            current_qend = qdf.index[i]
            current_spend = qdf.iloc[i]["avg_spend_2m"]

            X_train = train["avg_spend_2m"].values.reshape(-1, 1)
            y_train = train["actual_revenue"].values

            if len(X_train) < 4 or np.isnan(X_train).any() or np.isnan(y_train).any():
                continue

            try:
                model = LinearRegression()
                model.fit(X_train, y_train)
                predicted = model.predict(np.array([[current_spend]]))[0]
            except Exception:
                continue

            # Naive consensus: trailing mean of actual revenue
            consensus = y_train.mean()
            nowcast_surprises[current_qend] = predicted - consensus

        all_results[ticker] = pd.Series(nowcast_surprises, dtype=float)

    if not all_results:
        return pd.DataFrame()

    result_df = pd.DataFrame(all_results).sort_index()
    result_df.index.name = "quarter_end"
    return result_df


# ---------------------------------------------------------------------------
# Nowcast accuracy metrics
# ---------------------------------------------------------------------------

def evaluate_nowcast_accuracy(
    nowcast_df: pd.DataFrame,
    revenue_surprise_df: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate nowcast accuracy by comparing with realized revenue surprise.

    Computes the Spearman correlation between nowcast surprises and realized
    revenue surprises, and the fraction of quarters where the sign of the
    nowcast matches the direction of the actual surprise.

    Args:
        nowcast_df: pd.DataFrame of nowcast surprises (quarter-end × tickers).
        revenue_surprise_df: pd.DataFrame of realized surprises from
            :func:`~src.common.data_loader.compute_revenue_surprise`.

    Returns:
        pd.DataFrame with columns ``spearman_rho``, ``directional_accuracy``
        indexed by ticker.
    """
    from scipy import stats as sp_stats

    common_idx = nowcast_df.index.intersection(revenue_surprise_df.index)
    common_cols = nowcast_df.columns.intersection(revenue_surprise_df.columns)

    rows: list[dict] = []
    for ticker in common_cols:
        nc = nowcast_df.loc[common_idx, ticker].dropna()
        rs = revenue_surprise_df.loc[common_idx, ticker].dropna()
        both_idx = nc.index.intersection(rs.index)
        if len(both_idx) < 4:
            rows.append({"ticker": ticker, "spearman_rho": np.nan, "directional_accuracy": np.nan})
            continue

        rho, _ = sp_stats.spearmanr(nc.loc[both_idx], rs.loc[both_idx])
        dir_acc = (np.sign(nc.loc[both_idx]) == np.sign(rs.loc[both_idx])).mean()
        rows.append({
            "ticker": ticker,
            "spearman_rho": round(float(rho), 4),
            "directional_accuracy": round(float(dir_acc), 4),
        })

    return pd.DataFrame(rows).set_index("ticker")
