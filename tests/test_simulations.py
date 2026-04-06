"""
tests/test_simulations.py
==========================
Unit tests for the simulation modules:

- src/satellite/simulate_traffic.py
- src/transactions/simulate_transactions.py
- src/sentiment/fetch_sentiment.py  (simulation branch)

All tests use small date ranges and canned ticker lists to avoid network
calls and keep run time short.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

import config
from src.satellite.simulate_traffic import simulate_satellite_traffic
from src.transactions.simulate_transactions import simulate_card_spend
from src.sentiment.fetch_sentiment import compute_reddit_wsb_mentions


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

START = "2022-01-01"
END = "2022-12-31"
SAT_TICKERS = config.SATELLITE_TICKERS[:5]    # WMT TGT COST HD LOW
TXN_TICKERS = config.TRANSACTION_TICKERS[:5]  # same 5
SENT_TICKERS = config.SENTIMENT_TICKERS[:5]


# ---------------------------------------------------------------------------
# Satellite traffic tests
# ---------------------------------------------------------------------------

class TestSimulateSatelliteTraffic:
    """Tests for simulate_satellite_traffic."""

    def test_returns_dataframe(self) -> None:
        """Function should return a pd.DataFrame."""
        df = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=42)
        assert isinstance(df, pd.DataFrame)

    def test_columns_match_tickers(self) -> None:
        """Columns should exactly match the requested tickers."""
        df = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=42)
        assert list(df.columns) == SAT_TICKERS

    def test_index_is_datetime(self) -> None:
        """Index should be a DatetimeIndex."""
        df = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=42)
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_index_within_date_range(self) -> None:
        """All index dates should fall within [start, end]."""
        df = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=42)
        assert df.index.min() >= pd.Timestamp(START)
        assert df.index.max() <= pd.Timestamp(END)

    def test_correct_number_of_weeks(self) -> None:
        """Number of rows should match weekly (W-FRI) date range length."""
        expected_index = pd.date_range(start=START, end=END, freq="W-FRI")
        df = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=42)
        assert len(df) == len(expected_index)

    def test_all_values_positive(self) -> None:
        """All traffic values should be strictly positive (vehicles > 0)."""
        df = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=42)
        assert (df > 0).all().all(), "Found non-positive traffic values."

    def test_no_nan_values(self) -> None:
        """There should be no NaN values in the simulated traffic."""
        df = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=42)
        assert not df.isna().any().any(), "Unexpected NaN values in traffic data."

    def test_wmt_higher_than_bby(self) -> None:
        """WMT mean traffic should be significantly higher than BBY (per base config)."""
        tickers = ["WMT", "BBY"]
        df = simulate_satellite_traffic(tickers, START, END, seed=42)
        assert df["WMT"].mean() > df["BBY"].mean() * 2, (
            f"WMT mean ({df['WMT'].mean():.0f}) not substantially "
            f"greater than BBY mean ({df['BBY'].mean():.0f})."
        )

    def test_amzn_low_traffic(self) -> None:
        """AMZN traffic should be much lower than WMT (it is the placebo)."""
        tickers = ["WMT", "AMZN"]
        df = simulate_satellite_traffic(tickers, START, END, seed=42)
        assert df["AMZN"].mean() < df["WMT"].mean() * 0.10, (
            "AMZN traffic is not sufficiently lower than WMT (placebo check failed)."
        )

    def test_reproducibility(self) -> None:
        """Same seed should produce identical results."""
        df1 = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=7)
        df2 = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=7)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self) -> None:
        """Different seeds should produce different results."""
        df1 = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=1)
        df2 = simulate_satellite_traffic(SAT_TICKERS, START, END, seed=2)
        assert not df1.equals(df2)

    def test_seasonal_peak_in_q4(self) -> None:
        """Over a multi-year period, December weeks should average higher than June weeks.

        We use a multi-year window (2019-2022) and compare the December peak month
        against the June trough to give the sinusoidal seasonal component room to
        dominate the shorter-term revenue-growth trend.
        """
        df = simulate_satellite_traffic(["WMT"], "2019-01-01", "2022-12-31", seed=42)
        # Use December (peak week 48) vs. June (mid-year trough)
        dec_mean = df[df.index.month == 12]["WMT"].mean()
        jun_mean = df[df.index.month == 6]["WMT"].mean()
        # The seasonal amplitude is 30% of base so December should be clearly above June
        assert dec_mean > jun_mean, (
            f"December mean ({dec_mean:.0f}) not greater than June mean ({jun_mean:.0f})."
        )

    def test_multi_year_date_range(self) -> None:
        """Function should handle multi-year date ranges correctly."""
        df = simulate_satellite_traffic(["WMT"], "2019-01-01", "2021-12-31", seed=42)
        assert len(df) > 100  # at least ~150 weekly rows for 3 years
        assert df.index.min() >= pd.Timestamp("2019-01-01")
        assert df.index.max() <= pd.Timestamp("2021-12-31")


# ---------------------------------------------------------------------------
# Transaction spend tests
# ---------------------------------------------------------------------------

class TestSimulateCardSpend:
    """Tests for simulate_card_spend."""

    def test_returns_dataframe(self) -> None:
        df = simulate_card_spend(TXN_TICKERS, START, END, seed=43)
        assert isinstance(df, pd.DataFrame)

    def test_columns_match_tickers(self) -> None:
        df = simulate_card_spend(TXN_TICKERS, START, END, seed=43)
        assert list(df.columns) == TXN_TICKERS

    def test_index_is_month_end(self) -> None:
        """Index should be month-end DatetimeIndex."""
        df = simulate_card_spend(TXN_TICKERS, START, END, seed=43)
        assert isinstance(df.index, pd.DatetimeIndex)
        # All dates should be end-of-month
        expected = pd.date_range(start=START, end=END, freq="ME")
        assert len(df) == len(expected)

    def test_all_values_positive(self) -> None:
        df = simulate_card_spend(TXN_TICKERS, START, END, seed=43)
        assert (df > 0).all().all(), "Found non-positive spend values."

    def test_no_nan_values(self) -> None:
        df = simulate_card_spend(TXN_TICKERS, START, END, seed=43)
        assert not df.isna().any().any()

    def test_wmt_higher_than_dltr(self) -> None:
        """WMT spend should be much higher than DLTR (per base config)."""
        tickers = ["WMT", "DLTR"]
        df = simulate_card_spend(tickers, START, END, seed=43)
        assert df["WMT"].mean() > df["DLTR"].mean() * 5

    def test_reproducibility(self) -> None:
        df1 = simulate_card_spend(TXN_TICKERS, START, END, seed=10)
        df2 = simulate_card_spend(TXN_TICKERS, START, END, seed=10)
        pd.testing.assert_frame_equal(df1, df2)

    def test_holiday_seasonality_retail(self) -> None:
        """WMT December spend should exceed WMT July spend."""
        df = simulate_card_spend(["WMT"], "2022-01-01", "2022-12-31", seed=43)
        dec_spend = df.loc[df.index.month == 12, "WMT"].values[0]
        jul_spend = df.loc[df.index.month == 7, "WMT"].values[0]
        assert dec_spend > jul_spend, (
            f"December spend ({dec_spend:.0f}) not greater than July ({jul_spend:.0f})."
        )

    def test_index_within_date_range(self) -> None:
        df = simulate_card_spend(TXN_TICKERS, START, END, seed=43)
        assert df.index.min() >= pd.Timestamp(START)
        assert df.index.max() <= pd.Timestamp(END)


# ---------------------------------------------------------------------------
# Reddit WSB mentions tests
# ---------------------------------------------------------------------------

class TestComputeRedditWsbMentions:
    """Tests for compute_reddit_wsb_mentions (simulated)."""

    def test_returns_dataframe(self) -> None:
        df = compute_reddit_wsb_mentions(SENT_TICKERS, START, END, seed=45)
        assert isinstance(df, pd.DataFrame)

    def test_columns_match_tickers(self) -> None:
        df = compute_reddit_wsb_mentions(SENT_TICKERS, START, END, seed=45)
        assert list(df.columns) == SENT_TICKERS

    def test_all_values_non_negative(self) -> None:
        """Mention counts cannot be negative."""
        df = compute_reddit_wsb_mentions(SENT_TICKERS, START, END, seed=45)
        assert (df >= 0).all().all()

    def test_no_nan_values(self) -> None:
        df = compute_reddit_wsb_mentions(SENT_TICKERS, START, END, seed=45)
        assert not df.isna().any().any()

    def test_weekly_index(self) -> None:
        """Index should be weekly (W-FRI)."""
        df = compute_reddit_wsb_mentions(SENT_TICKERS, START, END, seed=45)
        expected = pd.date_range(start=START, end=END, freq="W-FRI")
        assert len(df) == len(expected)

    def test_reproducibility(self) -> None:
        df1 = compute_reddit_wsb_mentions(SENT_TICKERS, START, END, seed=99)
        df2 = compute_reddit_wsb_mentions(SENT_TICKERS, START, END, seed=99)
        pd.testing.assert_frame_equal(df1, df2)
