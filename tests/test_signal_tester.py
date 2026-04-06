"""
tests/test_signal_tester.py
============================
Unit tests for src/common/signal_tester.py.

Tests cover:
- IC computation on a perfect / inverse signal.
- IC summary statistics.
- quantile_backtest column count.
- long_short_backtest return type and index.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.common.signal_tester import (
    compute_ic,
    ic_summary,
    quantile_backtest,
    long_short_backtest,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_DATES = 24
N_TICKERS = 10
TICKERS = [f"T{i:02d}" for i in range(N_TICKERS)]

# Create a perfectly monotone date range (monthly)
DATES = pd.date_range("2020-01-31", periods=N_DATES, freq="ME")


def make_perfect_signal_and_returns(
    n_dates: int = N_DATES,
    n_tickers: int = N_TICKERS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a signal and forward-return DataFrame with perfect positive rank correlation.

    The signal for each date is simply [0, 1, 2, …, n_tickers-1].
    The return is the same ordering multiplied by a positive constant, so
    Spearman IC should be exactly +1.0 on each date.
    """
    tickers = [f"T{i:02d}" for i in range(n_tickers)]
    dates = pd.date_range("2020-01-31", periods=n_dates, freq="ME")

    signal_data = np.tile(np.arange(n_tickers, dtype=float), (n_dates, 1))
    return_data = signal_data * 0.01  # perfectly correlated

    signal_df = pd.DataFrame(signal_data, index=dates, columns=tickers)
    return_df = pd.DataFrame(return_data, index=dates, columns=tickers)
    return signal_df, return_df


def make_inverse_signal_and_returns() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create signal and returns with perfect *negative* rank correlation (IC ≈ −1)."""
    signal_df, return_df = make_perfect_signal_and_returns()
    # Reverse the return ordering
    return_df = return_df.iloc[:, ::-1].values  # numpy array
    tickers = signal_df.columns.tolist()
    return_df = pd.DataFrame(return_df, index=signal_df.index, columns=tickers)
    return signal_df, return_df


def make_random_signal_and_returns(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create uncorrelated signal and returns (IC ≈ 0)."""
    rng = np.random.default_rng(seed)
    tickers = TICKERS
    signal_data = rng.standard_normal((N_DATES, N_TICKERS))
    return_data = rng.standard_normal((N_DATES, N_TICKERS))
    signal_df = pd.DataFrame(signal_data, index=DATES, columns=tickers)
    return_df = pd.DataFrame(return_data, index=DATES, columns=tickers)
    return signal_df, return_df


# ---------------------------------------------------------------------------
# compute_ic tests
# ---------------------------------------------------------------------------

class TestComputeIC:
    def test_perfect_signal_ic_equals_one(self) -> None:
        """IC should be exactly 1.0 for a perfectly rank-correlated signal."""
        sig, ret = make_perfect_signal_and_returns()
        ic = compute_ic(sig, ret)
        assert isinstance(ic, pd.Series)
        assert len(ic) == N_DATES
        assert (ic.round(10) == 1.0).all(), f"Expected all ICs = 1.0, got: {ic.describe()}"

    def test_inverse_signal_ic_equals_minus_one(self) -> None:
        """IC should be exactly -1.0 for a perfectly inversely ranked signal."""
        sig, ret = make_inverse_signal_and_returns()
        ic = compute_ic(sig, ret)
        assert isinstance(ic, pd.Series)
        assert (ic.round(10) == -1.0).all(), f"Expected all ICs = -1.0, got: {ic.describe()}"

    def test_random_signal_ic_near_zero(self) -> None:
        """Mean IC of uncorrelated signal should be close to 0."""
        sig, ret = make_random_signal_and_returns(seed=42)
        ic = compute_ic(sig, ret)
        mean_ic = ic.mean()
        assert abs(mean_ic) < 0.25, f"Mean IC of random signal too large: {mean_ic}"

    def test_ic_index_is_datetime(self) -> None:
        """IC series index should be DatetimeIndex."""
        sig, ret = make_perfect_signal_and_returns()
        ic = compute_ic(sig, ret)
        assert isinstance(ic.index, pd.DatetimeIndex)

    def test_ic_with_missing_data(self) -> None:
        """IC should handle NaN values gracefully by dropping them."""
        sig, ret = make_perfect_signal_and_returns()
        # Introduce NaNs in signal
        sig.iloc[0, :3] = np.nan
        sig.iloc[1, 5:] = np.nan
        ic = compute_ic(sig, ret)
        # Should still compute IC for dates with >= 3 valid observations
        assert ic.notna().any()

    def test_ic_values_in_valid_range(self) -> None:
        """All IC values should be in the [-1, 1] range."""
        sig, ret = make_random_signal_and_returns(seed=99)
        ic = compute_ic(sig, ret)
        assert (ic.dropna() >= -1.0).all()
        assert (ic.dropna() <= 1.0).all()

    def test_ic_returns_series_name(self) -> None:
        """IC series should be named 'IC'."""
        sig, ret = make_perfect_signal_and_returns()
        ic = compute_ic(sig, ret)
        assert ic.name == "IC"

    def test_ic_insufficient_data_skipped(self) -> None:
        """Dates with fewer than 3 valid tickers should be skipped."""
        sig, ret = make_perfect_signal_and_returns(n_tickers=2)
        # n_tickers=2 < 3 threshold
        ic = compute_ic(sig, ret)
        assert len(ic) == 0  # all dates should be skipped


# ---------------------------------------------------------------------------
# ic_summary tests
# ---------------------------------------------------------------------------

class TestICSummary:
    def test_summary_keys(self) -> None:
        """ic_summary should return all expected keys."""
        sig, ret = make_perfect_signal_and_returns()
        ic = compute_ic(sig, ret)
        summary = ic_summary(ic)
        expected_keys = {"mean_ic", "ic_std", "ic_ir", "t_stat", "p_value", "hit_rate", "n_periods"}
        assert set(summary.keys()) == expected_keys

    def test_perfect_signal_summary(self) -> None:
        """Perfect signal IC series should yield mean=1.0, hit_rate=1.0."""
        sig, ret = make_perfect_signal_and_returns()
        ic = compute_ic(sig, ret)
        summary = ic_summary(ic)
        assert abs(summary["mean_ic"] - 1.0) < 1e-6
        assert summary["hit_rate"] == 1.0
        assert summary["n_periods"] == N_DATES

    def test_empty_ic_series(self) -> None:
        """Empty IC series should return NaN for all stats."""
        summary = ic_summary(pd.Series([], dtype=float))
        assert all(np.isnan(v) for v in summary.values())

    def test_t_stat_significant_for_perfect_signal(self) -> None:
        """T-stat should be very large for a perfect signal."""
        sig, ret = make_perfect_signal_and_returns(n_dates=60)
        ic = compute_ic(sig, ret)
        summary = ic_summary(ic)
        # With IC=1 and 0 std, t_stat will be inf or very large
        # In practice std will be tiny numerical noise, so just check it's positive large
        assert summary["t_stat"] > 0


# ---------------------------------------------------------------------------
# quantile_backtest tests
# ---------------------------------------------------------------------------

class TestQuantileBacktest:
    def test_correct_number_of_quantiles(self) -> None:
        """quantile_backtest should return exactly n_quantiles columns."""
        for n_q in [3, 5, 10]:
            sig, ret = make_perfect_signal_and_returns()
            q_df = quantile_backtest(sig, ret, n_quantiles=n_q)
            assert len(q_df.columns) == n_q, f"Expected {n_q} quantile columns, got {len(q_df.columns)}"

    def test_column_names(self) -> None:
        """Columns should be Q1, Q2, …, Qn."""
        sig, ret = make_perfect_signal_and_returns()
        q_df = quantile_backtest(sig, ret, n_quantiles=5)
        expected = ["Q1", "Q2", "Q3", "Q4", "Q5"]
        assert list(q_df.columns) == expected

    def test_monotone_returns_for_perfect_signal(self) -> None:
        """For a perfect signal, average quantile returns should be monotonically increasing."""
        sig, ret = make_perfect_signal_and_returns()
        q_df = quantile_backtest(sig, ret, n_quantiles=5)
        avg = q_df.mean()
        # Q1 < Q2 < ... < Q5
        diffs = avg.diff().dropna()
        assert (diffs > 0).all(), f"Quantile returns not monotone: {avg.tolist()}"

    def test_returns_same_date_index(self) -> None:
        """Output DataFrame should share the same date index as the inputs."""
        sig, ret = make_perfect_signal_and_returns()
        q_df = quantile_backtest(sig, ret, n_quantiles=5)
        assert q_df.index.equals(sig.index)

    def test_insufficient_data_produces_nan(self) -> None:
        """Dates with fewer stocks than n_quantiles should produce NaN rows."""
        # Only 3 tickers, 5 quantiles → insufficient
        sig, ret = make_perfect_signal_and_returns(n_tickers=3)
        q_df = quantile_backtest(sig, ret, n_quantiles=5)
        assert q_df.isna().all().all()


# ---------------------------------------------------------------------------
# long_short_backtest tests
# ---------------------------------------------------------------------------

class TestLongShortBacktest:
    def _make_prices(self, seed: int = 0) -> pd.DataFrame:
        """Build a simple synthetic price matrix."""
        rng = np.random.default_rng(seed)
        dates = pd.date_range("2020-01-01", periods=500, freq="B")
        log_returns = rng.normal(0.0002, 0.015, (len(dates), N_TICKERS))
        px = np.exp(np.cumsum(log_returns, axis=0)) * 100
        return pd.DataFrame(px, index=dates, columns=TICKERS)

    def test_returns_series(self) -> None:
        """long_short_backtest should return a pd.Series."""
        sig, _ = make_perfect_signal_and_returns()
        prices = self._make_prices()
        result = long_short_backtest(sig, prices, n_quantiles=5)
        assert isinstance(result, pd.Series)

    def test_datetime_index(self) -> None:
        """Return series index should be DatetimeIndex."""
        sig, _ = make_perfect_signal_and_returns()
        prices = self._make_prices()
        result = long_short_backtest(sig, prices, n_quantiles=5)
        assert isinstance(result.index, pd.DatetimeIndex)

    def test_no_future_data_in_returns(self) -> None:
        """Return series should not extend beyond price data."""
        sig, _ = make_perfect_signal_and_returns()
        prices = self._make_prices()
        result = long_short_backtest(sig, prices, n_quantiles=5)
        assert result.index.max() <= prices.index.max()

    def test_returns_finite(self) -> None:
        """All non-NaN return values should be finite."""
        sig, _ = make_perfect_signal_and_returns()
        prices = self._make_prices()
        result = long_short_backtest(sig, prices, n_quantiles=5)
        assert np.isfinite(result.dropna().values).all()
