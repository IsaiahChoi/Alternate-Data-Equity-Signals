"""
src/common/data_loader.py
=========================
Utilities for fetching and processing market and fundamental data.

All data is sourced from yfinance (free, public). No proprietary feeds
are required for the common layer.
"""

from __future__ import annotations

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Price data
# ---------------------------------------------------------------------------

def fetch_prices(
    tickers: List[str],
    start: str,
    end: str,
    price_col: str = "Adj Close",
) -> pd.DataFrame:
    """Download daily adjusted close prices for a list of tickers.

    Args:
        tickers: List of ticker symbols (e.g. ['WMT', 'TGT']).
        start: Start date string in 'YYYY-MM-DD' format (inclusive).
        end: End date string in 'YYYY-MM-DD' format (inclusive).
        price_col: Column to extract from yfinance download; defaults to
            'Adj Close'.

    Returns:
        pd.DataFrame with DatetimeIndex (business days), columns = tickers.
        Missing values are forward-filled within each ticker then dropped at
        the head if still NaN.
    """
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw[price_col].copy()
    else:
        # Single ticker — yfinance returns flat columns
        prices = raw[[price_col]].copy()
        prices.columns = tickers

    prices = prices.ffill().dropna(how="all")
    prices.index = pd.DatetimeIndex(prices.index)
    prices.index.name = "date"
    return prices


# ---------------------------------------------------------------------------
# Quarterly revenue
# ---------------------------------------------------------------------------

def _try_get_quarterly_revenue(ticker_obj: yf.Ticker) -> pd.Series | None:
    """Attempt to extract quarterly Total Revenue from multiple yfinance attrs.

    Args:
        ticker_obj: An instantiated yf.Ticker object.

    Returns:
        pd.Series indexed by quarter-end date, or None if unavailable.
    """
    for attr in ("quarterly_financials", "quarterly_income_stmt"):
        try:
            df = getattr(ticker_obj, attr)
            if df is None or df.empty:
                continue
            # Row labels differ slightly between yfinance versions
            for row_label in ("Total Revenue", "TotalRevenue", "Revenue"):
                if row_label in df.index:
                    series = df.loc[row_label].dropna()
                    series.index = pd.DatetimeIndex(series.index)
                    series = series.sort_index()
                    return series
        except Exception:
            continue
    return None


def fetch_quarterly_revenue(tickers: List[str]) -> pd.DataFrame:
    """Fetch quarterly total revenue for each ticker via yfinance.

    Tries ``quarterly_financials`` first, then ``quarterly_income_stmt``
    as a fallback.

    Args:
        tickers: List of ticker symbols.

    Returns:
        pd.DataFrame indexed by quarter-end date (DatetimeIndex), columns =
        tickers, values = total revenue in USD (as reported by yfinance).
        Columns with no data are filled with NaN.
    """
    revenue_dict: Dict[str, pd.Series] = {}

    for ticker in tqdm(tickers, desc="Fetching quarterly revenue", unit="ticker"):
        obj = yf.Ticker(ticker)
        series = _try_get_quarterly_revenue(obj)
        if series is not None and not series.empty:
            revenue_dict[ticker] = series
        else:
            revenue_dict[ticker] = pd.Series(dtype=float)

    # Align on a common quarterly DatetimeIndex
    revenue_df = pd.DataFrame(revenue_dict)
    revenue_df = revenue_df.sort_index()
    revenue_df.index.name = "quarter_end"
    return revenue_df


# ---------------------------------------------------------------------------
# Revenue surprise
# ---------------------------------------------------------------------------

def compute_revenue_surprise(revenue_df: pd.DataFrame) -> pd.DataFrame:
    """Compute standardized revenue surprise for each ticker-quarter.

    Surprise is defined as::

        surprise = (actual_revenue - trailing_4q_mean) / trailing_4q_std

    The trailing statistics use the 4 quarters *prior* to the current
    quarter (no look-ahead).

    Args:
        revenue_df: pd.DataFrame as returned by :func:`fetch_quarterly_revenue`.
            Indexed by quarter-end date, columns = tickers.

    Returns:
        pd.DataFrame of the same shape as *revenue_df*, containing
        standardized revenue surprises. Quarters with insufficient history
        (fewer than 4 prior quarters) are NaN.
    """
    surprise_df = pd.DataFrame(index=revenue_df.index, columns=revenue_df.columns, dtype=float)

    for ticker in revenue_df.columns:
        series = revenue_df[ticker].dropna()
        if len(series) < 5:
            continue
        for i in range(4, len(series)):
            window = series.iloc[i - 4 : i]
            mean = window.mean()
            std = window.std(ddof=1)
            actual = series.iloc[i]
            surprise_df.loc[series.index[i], ticker] = (
                (actual - mean) / std if std > 0 else 0.0
            )

    return surprise_df.astype(float)


# ---------------------------------------------------------------------------
# Forward returns
# ---------------------------------------------------------------------------

def compute_forward_returns(
    prices: pd.DataFrame,
    horizons: List[int] | None = None,
) -> Dict[int, pd.DataFrame]:
    """Compute N-day forward returns for each ticker.

    The return for horizon *h* on date *t* is::

        fwd_return(t, h) = price(t + h) / price(t) - 1

    No look-ahead: the signal at date *t* should use the return starting
    at *t + 1* (i.e., entry at next-day open). We shift by one additional
    day so that:

        fwd_return_aligned(t) = price(t + h + 1) / price(t + 1) - 1

    This convention is enforced in signal_tester functions.

    Args:
        prices: pd.DataFrame of adjusted close prices (date × ticker).
        horizons: List of integer trading-day horizons. Defaults to
            [5, 21, 63].

    Returns:
        Dict mapping horizon (int) → pd.DataFrame (date × ticker) of
        forward returns.  NaN where insufficient future data exists.
    """
    if horizons is None:
        horizons = [5, 21, 63]

    result: Dict[int, pd.DataFrame] = {}
    for h in horizons:
        # shift(-h) aligns future return to current date
        fwd = prices.shift(-h) / prices - 1
        result[h] = fwd.shift(-1)  # enter next day
    return result


# ---------------------------------------------------------------------------
# Helper: quarterly revenue growth (used by simulators)
# ---------------------------------------------------------------------------

def compute_revenue_growth(revenue_df: pd.DataFrame) -> pd.DataFrame:
    """Compute quarter-over-quarter revenue growth rates.

    Args:
        revenue_df: As returned by :func:`fetch_quarterly_revenue`.

    Returns:
        pd.DataFrame of the same shape, containing percentage growth
        rates (e.g. 0.05 = 5% QoQ growth).
    """
    return revenue_df.pct_change().replace([np.inf, -np.inf], np.nan)
