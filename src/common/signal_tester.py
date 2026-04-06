"""
src/common/signal_tester.py
============================
Core signal-testing framework shared across all three alternative-data
case studies.

All functions enforce the no-look-ahead convention: signals at date *t*
are tested against forward returns that begin at *t + 1*.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Information Coefficient (IC)
# ---------------------------------------------------------------------------

def compute_ic(
    signal_df: pd.DataFrame,
    forward_return_df: pd.DataFrame,
) -> pd.Series:
    """Compute cross-sectional Spearman IC between signal and forward return.

    For each date present in both DataFrames, rank the signal and the
    forward return cross-sectionally and compute their Spearman correlation.
    Dates with fewer than 3 valid observations are skipped.

    Args:
        signal_df: pd.DataFrame (date × ticker) containing the signal values.
            Signals must be *point-in-time* (no look-ahead).
        forward_return_df: pd.DataFrame (date × ticker) of forward returns
            aligned to the same dates as *signal_df*.

    Returns:
        pd.Series indexed by date, values = Spearman IC (range [−1, 1]).
    """
    # Align on common dates and tickers
    common_dates = signal_df.index.intersection(forward_return_df.index)
    common_tickers = signal_df.columns.intersection(forward_return_df.columns)

    sig = signal_df.loc[common_dates, common_tickers]
    ret = forward_return_df.loc[common_dates, common_tickers]

    ic_values: Dict[pd.Timestamp, float] = {}
    for date in common_dates:
        s = sig.loc[date].dropna()
        r = ret.loc[date].dropna()
        both = s.index.intersection(r.index)
        if len(both) < 3:
            continue
        rho, _ = stats.spearmanr(s.loc[both].values, r.loc[both].values)
        if not np.isnan(rho):
            ic_values[date] = float(rho)

    ic_series = pd.Series(ic_values, dtype=float)
    ic_series.index.name = "date"
    ic_series.name = "IC"
    return ic_series.sort_index()


def ic_summary(ic_series: pd.Series) -> Dict[str, float]:
    """Compute summary statistics for an IC time series.

    Args:
        ic_series: pd.Series of Spearman ICs as returned by
            :func:`compute_ic`.

    Returns:
        Dictionary containing:

        - ``mean_ic``: Mean IC across all dates.
        - ``ic_std``: Standard deviation of IC.
        - ``ic_ir``: IC Information Ratio = mean_ic / ic_std.
        - ``t_stat``: t-statistic testing mean_ic != 0.
        - ``p_value``: Two-sided p-value for the t-statistic.
        - ``hit_rate``: Fraction of periods where IC > 0.
        - ``n_periods``: Number of valid periods.
    """
    clean = ic_series.dropna()
    if len(clean) == 0:
        return {k: np.nan for k in ["mean_ic", "ic_std", "ic_ir", "t_stat", "p_value", "hit_rate", "n_periods"]}

    mean_ic = float(clean.mean())
    ic_std = float(clean.std(ddof=1))
    ic_ir = mean_ic / ic_std if ic_std > 0 else np.nan
    t_stat, p_value = stats.ttest_1samp(clean.values, 0.0)
    hit_rate = float((clean > 0).mean())

    return {
        "mean_ic": round(mean_ic, 6),
        "ic_std": round(ic_std, 6),
        "ic_ir": round(ic_ir, 4) if not np.isnan(ic_ir) else np.nan,
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_value), 6),
        "hit_rate": round(hit_rate, 4),
        "n_periods": int(len(clean)),
    }


# ---------------------------------------------------------------------------
# Quantile backtest
# ---------------------------------------------------------------------------

def quantile_backtest(
    signal_df: pd.DataFrame,
    forward_return_df: pd.DataFrame,
    n_quantiles: int = 5,
) -> pd.DataFrame:
    """Compute average forward return by signal quantile for each period.

    At each date:
    1. Rank all tickers by their signal value.
    2. Assign each ticker to a quantile bucket (1 = lowest, n_quantiles = highest).
    3. Compute the equal-weighted average forward return within each bucket.

    Args:
        signal_df: pd.DataFrame (date × ticker) of signal values.
        forward_return_df: pd.DataFrame (date × ticker) of forward returns.
        n_quantiles: Number of quantile buckets.

    Returns:
        pd.DataFrame indexed by date, columns = quantile labels
        (``Q1``, ``Q2``, …, ``Qn``), values = average forward return
        within that quantile on that date.
    """
    common_dates = signal_df.index.intersection(forward_return_df.index)
    common_tickers = signal_df.columns.intersection(forward_return_df.columns)

    sig = signal_df.loc[common_dates, common_tickers]
    ret = forward_return_df.loc[common_dates, common_tickers]

    q_labels = [f"Q{i}" for i in range(1, n_quantiles + 1)]
    results = []

    for date in common_dates:
        s = sig.loc[date].dropna()
        r = ret.loc[date].dropna()
        both = s.index.intersection(r.index)
        if len(both) < n_quantiles:
            results.append(pd.Series([np.nan] * n_quantiles, index=q_labels, name=date))
            continue

        ranks = s.loc[both].rank(method="first")
        labels_int = pd.qcut(ranks, q=n_quantiles, labels=False, duplicates="drop")
        row = {}
        for q_idx in range(n_quantiles):
            mask = labels_int == q_idx
            if mask.sum() > 0:
                row[f"Q{q_idx + 1}"] = r.loc[both[mask]].mean()
            else:
                row[f"Q{q_idx + 1}"] = np.nan
        results.append(pd.Series(row, name=date))

    q_df = pd.DataFrame(results, columns=q_labels)
    q_df.index.name = "date"
    return q_df


def average_quantile_returns(quantile_df: pd.DataFrame) -> pd.Series:
    """Compute mean return per quantile bucket over all dates.

    Args:
        quantile_df: As returned by :func:`quantile_backtest`.

    Returns:
        pd.Series indexed by quantile label, values = mean return.
    """
    return quantile_df.mean()


# ---------------------------------------------------------------------------
# Long-short backtest
# ---------------------------------------------------------------------------

def long_short_backtest(
    signal_df: pd.DataFrame,
    prices: pd.DataFrame,
    rebalance_freq: str = "ME",
    n_quantiles: int = 5,
    cost_bps: int = 10,
) -> pd.Series:
    """Monthly long-short backtest: long top quintile, short bottom quintile.

    Rebalances at the start of each month (or specified frequency).
    Portfolio is equal-weighted within each leg. Transaction costs are
    subtracted at each rebalance as a flat haircut on turnover.

    No look-ahead: the signal at the rebalance date determines portfolio
    weights, and returns are measured from the *next* trading day.

    Args:
        signal_df: pd.DataFrame (date × ticker) of signal values.
        prices: pd.DataFrame (date × ticker) of adjusted close prices.
        rebalance_freq: Pandas frequency string for rebalance dates.
            Defaults to ``'ME'`` (month-end).
        n_quantiles: Number of quantile buckets; top and bottom are used.
        cost_bps: One-way transaction cost in basis points (applied to
            turnover fraction at each rebalance).

    Returns:
        pd.Series of daily portfolio returns (long − short), indexed by date.
    """
    # Align data
    common_tickers = signal_df.columns.intersection(prices.columns)
    sig = signal_df[common_tickers]
    px = prices[common_tickers]

    # Rebalance dates: last available signal date in each period
    rebalance_dates = sig.resample(rebalance_freq).last().index

    daily_returns = px.pct_change()
    portfolio_returns: Dict[pd.Timestamp, float] = {}

    prev_long_weights: pd.Series | None = None
    prev_short_weights: pd.Series | None = None

    for i, reb_date in enumerate(rebalance_dates[:-1]):
        next_reb_date = rebalance_dates[i + 1]

        # Find closest available signal date on or before reb_date
        available = sig.index[sig.index <= reb_date]
        if len(available) == 0:
            continue
        sig_date = available[-1]

        s = sig.loc[sig_date].dropna()
        if len(s) < n_quantiles:
            continue

        quantile_cut = pd.qcut(s.rank(method="first"), q=n_quantiles, labels=False)
        long_tickers = s.index[quantile_cut == (n_quantiles - 1)].tolist()
        short_tickers = s.index[quantile_cut == 0].tolist()

        if not long_tickers or not short_tickers:
            continue

        long_w = pd.Series(1.0 / len(long_tickers), index=long_tickers)
        short_w = pd.Series(1.0 / len(short_tickers), index=short_tickers)

        # Compute turnover cost
        cost = 0.0
        if prev_long_weights is not None:
            long_turnover = (
                long_w.reindex(common_tickers, fill_value=0.0)
                - prev_long_weights.reindex(common_tickers, fill_value=0.0)
            ).abs().sum()
            short_turnover = (
                short_w.reindex(common_tickers, fill_value=0.0)
                - prev_short_weights.reindex(common_tickers, fill_value=0.0)  # type: ignore[union-attr]
            ).abs().sum()
            cost = (long_turnover + short_turnover) / 2 * cost_bps / 10_000

        prev_long_weights = long_w.reindex(common_tickers, fill_value=0.0)
        prev_short_weights = short_w.reindex(common_tickers, fill_value=0.0)

        # Daily returns for holding period (reb_date+1 .. next_reb_date)
        hold_dates = daily_returns.index[
            (daily_returns.index > reb_date) & (daily_returns.index <= next_reb_date)
        ]
        for j, day in enumerate(hold_dates):
            long_ret = daily_returns.loc[day, long_tickers].mean()
            short_ret = daily_returns.loc[day, short_tickers].mean()
            ls_ret = long_ret - short_ret
            # Deduct cost on first day of holding period
            if j == 0:
                ls_ret -= cost
            portfolio_returns[day] = ls_ret

    ret_series = pd.Series(portfolio_returns, dtype=float).sort_index()
    ret_series.index.name = "date"
    ret_series.name = "long_short_return"
    return ret_series


# ---------------------------------------------------------------------------
# Event study around earnings
# ---------------------------------------------------------------------------

def event_study_around_earnings(
    signal_df: pd.DataFrame,
    earnings_dates: pd.DataFrame,
    prices: pd.DataFrame,
    window: Tuple[int, int] = (-5, 21),
) -> pd.DataFrame:
    """Compute abnormal returns around earnings dates, split by signal strength.

    For each earnings event:
    1. Identify the signal rank of the stock *before* the earnings date
       (no look-ahead).
    2. Classify the stock as ``high_signal`` (top tercile) or
       ``low_signal`` (bottom tercile).
    3. Compute the stock's cumulative return from window[0] to window[1]
       relative to the earnings date.
    4. Aggregate across events.

    Args:
        signal_df: pd.DataFrame (date × ticker) of signal values.
        earnings_dates: pd.DataFrame with columns ``['ticker', 'date']``
            where ``date`` is the earnings announcement date.
        prices: pd.DataFrame (date × ticker) of adjusted close prices.
        window: Tuple (pre_days, post_days) defining the event window.
            Negative pre_days means days before the earnings date.

    Returns:
        pd.DataFrame indexed by relative day (``window[0]`` to
        ``window[1]``), with columns ``high_signal``, ``low_signal``,
        ``spread`` (high − low), each containing the cross-event average
        cumulative return at that relative day.
    """
    pre, post = window
    rel_days = list(range(pre, post + 1))
    high_cum: Dict[int, list] = {d: [] for d in rel_days}
    low_cum: Dict[int, list] = {d: [] for d in rel_days}

    price_dates = prices.index

    for _, row in earnings_dates.iterrows():
        ticker = row["ticker"]
        earn_date = pd.Timestamp(row["date"])

        if ticker not in prices.columns or ticker not in signal_df.columns:
            continue

        # Signal value just before earnings (no look-ahead)
        prior_sig_dates = signal_df.index[signal_df.index < earn_date]
        if len(prior_sig_dates) == 0:
            continue
        sig_date = prior_sig_dates[-1]
        sig_val = signal_df.loc[sig_date, ticker]
        if pd.isna(sig_val):
            continue

        # Cross-sectional rank at sig_date
        cross = signal_df.loc[sig_date].dropna()
        rank_pct = cross.rank(pct=True).get(ticker, np.nan)
        if np.isnan(rank_pct):
            continue

        is_high = rank_pct >= 2 / 3
        is_low = rank_pct <= 1 / 3
        if not (is_high or is_low):
            continue

        # Locate earnings date in price index
        earn_locs = price_dates.searchsorted(earn_date)
        if earn_locs >= len(price_dates):
            continue

        px_series = prices[ticker]
        base_idx = earn_locs

        cum_returns: Dict[int, float] = {}
        base_price = px_series.iloc[base_idx] if base_idx < len(px_series) else np.nan
        if pd.isna(base_price) or base_price == 0:
            continue

        for d in rel_days:
            idx = base_idx + d
            if 0 <= idx < len(px_series):
                cum_returns[d] = px_series.iloc[idx] / base_price - 1
            else:
                cum_returns[d] = np.nan

        for d in rel_days:
            val = cum_returns.get(d, np.nan)
            if is_high:
                high_cum[d].append(val)
            else:
                low_cum[d].append(val)

    rows = []
    for d in rel_days:
        h_vals = [v for v in high_cum[d] if not np.isnan(v)]
        l_vals = [v for v in low_cum[d] if not np.isnan(v)]
        h_mean = np.mean(h_vals) if h_vals else np.nan
        l_mean = np.mean(l_vals) if l_vals else np.nan
        rows.append(
            {
                "relative_day": d,
                "high_signal": h_mean,
                "low_signal": l_mean,
                "spread": (h_mean - l_mean) if not (np.isnan(h_mean) or np.isnan(l_mean)) else np.nan,
            }
        )

    result = pd.DataFrame(rows).set_index("relative_day")
    result.index.name = "relative_day"
    return result


# ---------------------------------------------------------------------------
# Helper: build earnings dates from yfinance calendar
# ---------------------------------------------------------------------------

def build_earnings_dates(tickers: list[str]) -> pd.DataFrame:
    """Attempt to build an earnings-date table from yfinance.

    Args:
        tickers: List of ticker symbols.

    Returns:
        pd.DataFrame with columns ``['ticker', 'date']``.
    """
    rows = []
    for ticker in tickers:
        try:
            obj = yf.Ticker(ticker)
            cal = obj.calendar
            if cal is not None:
                if isinstance(cal, dict):
                    earn_date = cal.get("Earnings Date")
                    if earn_date:
                        if hasattr(earn_date, "__iter__") and not isinstance(earn_date, str):
                            for d in earn_date:
                                rows.append({"ticker": ticker, "date": pd.Timestamp(d)})
                        else:
                            rows.append({"ticker": ticker, "date": pd.Timestamp(earn_date)})
                elif hasattr(cal, "loc"):
                    for col in ("Earnings Date", "earnings_date"):
                        if col in cal.columns:
                            for d in cal[col].dropna():
                                rows.append({"ticker": ticker, "date": pd.Timestamp(d)})
        except Exception:
            continue

    if not rows:
        return pd.DataFrame(columns=["ticker", "date"])

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    return df.drop_duplicates().reset_index(drop=True)
