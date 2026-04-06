"""
src/sentiment/sentiment_signal.py
===================================
Signal construction from news sentiment and social-media mention data.

Provides three signal types:

1. Sentiment momentum: rolling average of raw VADER scores.
2. Sentiment change: week-over-week first difference.
3. Attention signal: Z-score of abnormal mention counts vs. trailing baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Sentiment momentum
# ---------------------------------------------------------------------------

def compute_sentiment_momentum(
    sentiment_df: pd.DataFrame,
    window: int = 4,
) -> pd.DataFrame:
    """Compute rolling average sentiment (momentum signal).

    Averaging across a trailing window reduces noise and captures
    sustained shifts in market narrative rather than single-week spikes.

    Args:
        sentiment_df: pd.DataFrame (weekly DatetimeIndex, columns = tickers)
            of VADER compound sentiment scores in [-1, 1], as returned by
            :func:`~src.sentiment.fetch_sentiment.fetch_news_sentiment`.
        window: Number of weeks for the rolling average. Defaults to 4.

    Returns:
        pd.DataFrame of the same shape, containing trailing-``window``-week
        average sentiment. First ``window - 1`` rows will be NaN (or
        partially filled with ``min_periods=2``).
    """
    momentum = sentiment_df.rolling(window=window, min_periods=2).mean()
    momentum.index.name = "week_end"
    return momentum


# ---------------------------------------------------------------------------
# Sentiment change (week-over-week)
# ---------------------------------------------------------------------------

def compute_sentiment_change(sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """Compute week-over-week change in sentiment scores.

    This signal captures *transitions* in sentiment — a shift from
    negative to positive news is often more informative than the
    absolute level.

    Args:
        sentiment_df: pd.DataFrame (weekly, tickers as columns) of VADER
            sentiment scores.

    Returns:
        pd.DataFrame of the same shape, containing first differences::

            Δsentiment(t) = sentiment(t) - sentiment(t - 1)

        First row will be NaN.
    """
    delta = sentiment_df.diff(1)
    delta.index.name = "week_end"
    return delta


# ---------------------------------------------------------------------------
# Attention signal (abnormal mentions)
# ---------------------------------------------------------------------------

def compute_attention_signal(
    mentions_df: pd.DataFrame,
    trailing_weeks: int = 8,
) -> pd.DataFrame:
    """Compute the abnormal-attention Z-score signal from mention counts.

    Abnormal mentions are defined as::

        attention(t) = (mentions(t) - μ(t)) / σ(t)

    where μ and σ are computed over the trailing ``trailing_weeks`` weeks
    *prior* to week *t* (no look-ahead).

    High positive values indicate unusually elevated social-media discussion,
    which may precede return effects (either attention-driven momentum or
    overcrowding reversal, depending on the stock).

    Args:
        mentions_df: pd.DataFrame (weekly DatetimeIndex, columns = tickers)
            of mention counts, as returned by
            :func:`~src.sentiment.fetch_sentiment.compute_reddit_wsb_mentions`.
        trailing_weeks: Number of prior weeks for rolling statistics.
            Defaults to 8.

    Returns:
        pd.DataFrame of the same shape, containing standardized abnormal
        mention Z-scores. First ``trailing_weeks`` rows will be NaN.
    """
    # Use shift(1) so current week is not included in the baseline
    roll_mean = mentions_df.shift(1).rolling(window=trailing_weeks, min_periods=4).mean()
    roll_std = mentions_df.shift(1).rolling(window=trailing_weeks, min_periods=4).std(ddof=1)

    attention = (mentions_df - roll_mean) / roll_std.replace(0, np.nan)
    attention.index.name = "week_end"
    return attention


# ---------------------------------------------------------------------------
# Monthly resampling for IC testing
# ---------------------------------------------------------------------------

def sentiment_to_monthly_signal(
    sentiment_signal: pd.DataFrame,
    agg: str = "last",
) -> pd.DataFrame:
    """Resample a weekly sentiment signal to month-end frequency.

    No look-ahead: for each month-end date, uses the last available
    completed weekly signal within that month.

    Args:
        sentiment_signal: pd.DataFrame (weekly, tickers as columns) of
            any of the three sentiment-derived signals.
        agg: Aggregation method: ``'last'`` (default) or ``'mean'``.

    Returns:
        pd.DataFrame with month-end DatetimeIndex, columns = tickers.
    """
    if agg == "last":
        monthly = sentiment_signal.resample("ME").last()
    elif agg == "mean":
        monthly = sentiment_signal.resample("ME").mean()
    else:
        raise ValueError(f"Unsupported aggregation: {agg!r}")

    monthly.index.name = "month_end"
    return monthly


# ---------------------------------------------------------------------------
# Composite sentiment + attention signal
# ---------------------------------------------------------------------------

def compute_composite_sentiment_signal(
    sentiment_df: pd.DataFrame,
    mentions_df: pd.DataFrame,
    sentiment_weight: float = 0.6,
    attention_weight: float = 0.4,
    momentum_window: int = 4,
    attention_window: int = 8,
) -> pd.DataFrame:
    """Combine sentiment momentum and attention Z-score into a composite signal.

    The composite is a weighted average of the two standardized inputs:

    1. Sentiment momentum (``sentiment_weight``).
    2. Attention Z-score (``attention_weight``).

    Both inputs are Z-scored before blending to put them on a common scale.

    Args:
        sentiment_df: Weekly sentiment DataFrame (tickers as columns).
        mentions_df: Weekly mention-count DataFrame (tickers as columns).
        sentiment_weight: Weight for the sentiment component.
        attention_weight: Weight for the attention component.
        momentum_window: Rolling window for sentiment momentum.
        attention_window: Trailing window for attention Z-score.

    Returns:
        pd.DataFrame (weekly, tickers as columns) of the composite signal.
    """
    mom = compute_sentiment_momentum(sentiment_df, window=momentum_window)
    attn = compute_attention_signal(mentions_df, trailing_weeks=attention_window)

    # Standardize each component cross-sectionally (across tickers) per date
    mom_z = mom.sub(mom.mean(axis=1), axis=0).div(mom.std(axis=1).replace(0, np.nan), axis=0)
    attn_z = attn.sub(attn.mean(axis=1), axis=0).div(attn.std(axis=1).replace(0, np.nan), axis=0)

    composite = sentiment_weight * mom_z + attention_weight * attn_z
    composite.index.name = "week_end"
    return composite
