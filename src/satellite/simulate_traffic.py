"""
src/satellite/simulate_traffic.py
==================================
**SIMULATED DATA** — this module generates synthetic satellite-derived
parking-lot vehicle count data for demonstration purposes only.

In a real quantitative research project, you would source this data from
commercial satellite-imagery vendors such as:

  - Orbital Insight (now part of Maxar)
  - RS Metrics
  - Spaceknow
  - Descartes Labs

The simulation is designed to exhibit the statistical properties one
would expect from genuine satellite foot-traffic data:

1. Company-specific base traffic levels (from ``config.SATELLITE_BASE_TRAFFIC``).
2. A sinusoidal seasonal cycle peaking in week 48 (holiday season).
3. A trend component correlated with actual quarterly revenue growth
   interpolated from yfinance (adds fundamental validity to the signal).
4. Gaussian noise (σ = 15% of base).
5. AMZN is treated as a *placebo*: low, flat, uncorrelated traffic
   (Amazon has minimal physical retail relative to its revenue).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running as a standalone script from repo root
sys.path.insert(0, str(Path(__file__).parents[3]))

import config
from src.common.data_loader import fetch_quarterly_revenue, compute_revenue_growth


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SEASONAL_AMPLITUDE = 0.30   # 30% of base at peak (week 48)
_SEASONAL_PEAK_WEEK = 48     # holiday season
_NOISE_STD_FRACTION = 0.15   # Gaussian noise std as fraction of base
_TREND_SCALE = 0.50          # how strongly quarterly revenue growth maps to traffic trend


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def simulate_satellite_traffic(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate simulated weekly satellite-derived vehicle counts per retailer.

    **This is SIMULATED data.** Real satellite data is proprietary.
    See module docstring for vendor references.

    The simulation pipeline for each ticker:

    1. Set ``base_traffic`` from ``config.SATELLITE_BASE_TRAFFIC``
       (defaulting to a fraction of average revenue if not found).
    2. Compute sinusoidal seasonality with peak at week 48 (holidays).
    3. Interpolate quarterly revenue growth from yfinance to weekly
       frequency and add a scaled trend component.
    4. Add zero-mean Gaussian noise.
    5. AMZN: override with a low, noisy, uncorrelated series (placebo).
    6. Clip all values to be positive.

    Args:
        tickers: List of ticker symbols. Defaults to
            ``config.SATELLITE_TICKERS``.
        start: Start date string ``'YYYY-MM-DD'``. Defaults to
            ``config.DATE_START``.
        end: End date string ``'YYYY-MM-DD'``. Defaults to
            ``config.DATE_END``.
        seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame with ``DatetimeIndex`` (weekly, Friday week-ends),
        columns = tickers, values = estimated weekly vehicle counts
        (integer approximations).

    Note:
        AMZN traffic is intentionally low and uncorrelated to serve as
        a placebo / negative control for the signal-testing framework.
    """
    tickers = tickers or config.SATELLITE_TICKERS
    start = start or config.DATE_START
    end = end or config.DATE_END

    rng = np.random.default_rng(seed)

    # Build weekly date index (Friday)
    weekly_index = pd.date_range(start=start, end=end, freq="W-FRI")
    n_weeks = len(weekly_index)

    # -----------------------------------------------------------------------
    # Fetch quarterly revenue growth to embed a correlated trend
    # -----------------------------------------------------------------------
    try:
        rev_df = fetch_quarterly_revenue(tickers)
        growth_df = compute_revenue_growth(rev_df)
    except Exception:
        growth_df = pd.DataFrame()

    # -----------------------------------------------------------------------
    # Sinusoidal seasonality (same across tickers, scaled by company)
    # -----------------------------------------------------------------------
    week_numbers = np.array([d.isocalendar()[1] for d in weekly_index])
    # Sinusoid: peak at week _SEASONAL_PEAK_WEEK (week 48 = late November / holiday season).
    # Using cosine so that the argument is 0 at the peak week, giving cos(0) = 1.0 (maximum).
    # At the trough (26 weeks away, ~week 22-24 = late May), cos(pi) = -1.0.
    seasonal = np.cos(
        2 * np.pi * (week_numbers - _SEASONAL_PEAK_WEEK) / 52
    )
    # Scale: amplitude ± _SEASONAL_AMPLITUDE (values in [-1, 1])
    seasonal = seasonal * _SEASONAL_AMPLITUDE  # shape: (n_weeks,)

    # -----------------------------------------------------------------------
    # Per-ticker simulation
    # -----------------------------------------------------------------------
    result_dict: dict[str, np.ndarray] = {}

    for ticker in tickers:
        base = config.SATELLITE_BASE_TRAFFIC.get(ticker, 1_500)

        # ---- AMZN placebo: flat low traffic, no seasonal, no trend --------
        if ticker == "AMZN":
            amzn_base = config.SATELLITE_BASE_TRAFFIC.get("AMZN", 150)
            traffic = amzn_base + rng.normal(0, amzn_base * 0.20, n_weeks)
            result_dict[ticker] = np.clip(traffic, 10, None).astype(float)
            continue

        # ---- Trend from revenue growth -------------------------------------
        trend = np.zeros(n_weeks)
        if ticker in growth_df.columns and not growth_df[ticker].dropna().empty:
            g = growth_df[ticker].dropna()
            # Map quarterly growth onto weekly dates via forward-fill interpolation
            g_weekly = g.reindex(weekly_index, method="ffill")
            g_weekly = g_weekly.fillna(0.0)
            trend = g_weekly.values * _TREND_SCALE * base

        # ---- Noise --------------------------------------------------------
        noise = rng.normal(0, base * _NOISE_STD_FRACTION, n_weeks)

        # ---- Combine -------------------------------------------------------
        traffic = base * (1 + seasonal) + trend + noise
        result_dict[ticker] = np.clip(traffic, 10, None).astype(float)

    # -----------------------------------------------------------------------
    # Assemble DataFrame
    # -----------------------------------------------------------------------
    traffic_df = pd.DataFrame(result_dict, index=weekly_index)
    traffic_df.index.name = "week_end"
    traffic_df = traffic_df[tickers]  # maintain requested column order

    return traffic_df
