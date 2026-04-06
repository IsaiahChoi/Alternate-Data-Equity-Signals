"""
src/transactions/simulate_transactions.py
==========================================
**SIMULATED DATA** — this module generates synthetic monthly aggregated
credit-card spend data for demonstration purposes only.

In a production quantitative research system, aggregated consumer
transaction data is licensed from commercial vendors such as:

  - Earnest Research
  - Second Measure (acquired by Bloomberg)
  - Affinity Solutions
  - Yodlee (Envestnet)
  - Bloomberg Second Measure

The simulation is calibrated to be statistically plausible:

1. Base monthly spend from ``config.TRANSACTION_BASE_SPEND``.
2. A revenue-growth-correlated trend from yfinance quarterly data.
3. Retailer-specific seasonality (Q4 peak for hard-goods/apparel,
   Q3 peak for restaurants).
4. Gaussian noise (σ = 10% of base).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[3]))

import config
from src.common.data_loader import fetch_quarterly_revenue, compute_revenue_growth


# ---------------------------------------------------------------------------
# Ticker-specific seasonality profiles (month index: 0 = Jan, 11 = Dec)
# ---------------------------------------------------------------------------

# Retailers with strong holiday (Q4 = Oct-Dec) seasonality
_HOLIDAY_TICKERS = {"WMT", "TGT", "COST", "HD", "LOW", "DG", "DLTR", "KR", "BBY",
                    "NKE", "ROST", "TJX", "AMZN"}

# Restaurant chains with summer peak
_SUMMER_TICKERS = {"MCD", "SBUX"}


def _seasonal_multiplier(ticker: str, month: int) -> float:
    """Return a multiplicative seasonality factor for a given ticker and month.

    Args:
        ticker: Ticker symbol.
        month: Calendar month (1 = January, 12 = December).

    Returns:
        Float multiplier; 1.0 = neutral, >1.0 = above-average spending.
    """
    # Holiday peak: November (+20%), December (+35%), January (-15%)
    if ticker in _HOLIDAY_TICKERS:
        holiday_profile = {
            1: 0.85, 2: 0.90, 3: 0.95, 4: 0.98,
            5: 1.00, 6: 0.98, 7: 0.97, 8: 0.99,
            9: 1.02, 10: 1.10, 11: 1.20, 12: 1.35,
        }
        return holiday_profile.get(month, 1.0)

    # Summer peak: June (+15%), July (+20%), August (+10%)
    if ticker in _SUMMER_TICKERS:
        summer_profile = {
            1: 0.90, 2: 0.92, 3: 0.95, 4: 0.98,
            5: 1.05, 6: 1.15, 7: 1.20, 8: 1.10,
            9: 1.00, 10: 0.95, 11: 0.93, 12: 0.97,
        }
        return summer_profile.get(month, 1.0)

    # Default: mild Q4 bump
    default_profile = {
        1: 0.93, 2: 0.94, 3: 0.97, 4: 0.99,
        5: 1.00, 6: 1.00, 7: 0.99, 8: 1.00,
        9: 1.01, 10: 1.03, 11: 1.07, 12: 1.10,
    }
    return default_profile.get(month, 1.0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_card_spend(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    seed: int = 43,
) -> pd.DataFrame:
    """Generate simulated monthly aggregated credit-card spend ($ millions).

    **This is SIMULATED data.** Real transaction data is proprietary.
    See module docstring for vendor references.

    The simulation pipeline for each ticker:

    1. Set ``base_spend`` from ``config.TRANSACTION_BASE_SPEND``
       (default: mean quarterly revenue / 3 where available).
    2. Compute revenue-growth-correlated trend by interpolating quarterly
       yfinance revenue growth to monthly frequency.
    3. Apply ticker-specific monthly seasonality multipliers.
    4. Add zero-mean Gaussian noise (σ = 10% of base).
    5. Clip all values positive.

    Args:
        tickers: List of ticker symbols. Defaults to
            ``config.TRANSACTION_TICKERS``.
        start: Start date string ``'YYYY-MM-DD'``. Defaults to
            ``config.DATE_START``.
        end: End date string ``'YYYY-MM-DD'``. Defaults to
            ``config.DATE_END``.
        seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame with month-end DatetimeIndex, columns = tickers,
        values = estimated monthly aggregated card spend in USD millions.
    """
    tickers = tickers or config.TRANSACTION_TICKERS
    start = start or config.DATE_START
    end = end or config.DATE_END

    rng = np.random.default_rng(seed)

    # Monthly date index (month-end)
    monthly_index = pd.date_range(start=start, end=end, freq="ME")
    n_months = len(monthly_index)

    # -----------------------------------------------------------------------
    # Revenue growth trend from yfinance
    # -----------------------------------------------------------------------
    try:
        rev_df = fetch_quarterly_revenue(tickers)
        growth_df = compute_revenue_growth(rev_df)
    except Exception:
        growth_df = pd.DataFrame()

    # -----------------------------------------------------------------------
    # Per-ticker simulation
    # -----------------------------------------------------------------------
    result_dict: dict[str, np.ndarray] = {}

    for ticker in tickers:
        base = config.TRANSACTION_BASE_SPEND.get(ticker, 2_000)

        # ---- Revenue-growth trend -----------------------------------------
        trend = np.zeros(n_months)
        if ticker in growth_df.columns and not growth_df[ticker].dropna().empty:
            g = growth_df[ticker].dropna()
            g_monthly = g.reindex(monthly_index, method="ffill").fillna(0.0)
            # Cumulative trend multiplier from revenue growth
            trend = g_monthly.values * base * 0.6  # scale factor

        # ---- Seasonality --------------------------------------------------
        seasonal_mult = np.array([_seasonal_multiplier(ticker, m.month) for m in monthly_index])

        # ---- Noise --------------------------------------------------------
        noise = rng.normal(0, base * 0.10, n_months)

        # ---- Combine -------------------------------------------------------
        spend = base * seasonal_mult + trend + noise
        result_dict[ticker] = np.clip(spend, 10, None).astype(float)

    # -----------------------------------------------------------------------
    # Assemble DataFrame
    # -----------------------------------------------------------------------
    spend_df = pd.DataFrame(result_dict, index=monthly_index)
    spend_df.index.name = "month_end"
    spend_df = spend_df[tickers]

    return spend_df
