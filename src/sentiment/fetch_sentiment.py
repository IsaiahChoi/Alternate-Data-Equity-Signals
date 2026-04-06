"""
src/sentiment/fetch_sentiment.py
=================================
Fetch and score news sentiment for each ticker.

**Primary approach**: Use yfinance ``.news`` to retrieve recent headlines
for each ticker, then score each headline with VADER (Valence Aware
Dictionary and sEntiment Reasoner), a rule-based sentiment analyzer that
works well on short financial news text.

**Fallback (simulation)**: When yfinance does not return sufficient news
(e.g., for historical back-tests), generate plausible sentiment scores
correlated with forward returns plus noise. This fallback is clearly
marked and is for demonstration only.

**Reddit / WSB mentions**: Since pushshift.io and the Reddit API require
authentication, weekly mention counts are simulated with earnings-date
spikes.

Real data sources for a production implementation:

  - News sentiment: RavenPack, Refinitiv News Analytics, Bloomberg News,
    Benzinga Pro, Tiingo (free tier available)
  - Social media: Reddit API (PRAW), Pushshift.io archive, StockTwits API
  - Web scraping: SEC 8-K filings via EDGAR full-text search
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parents[3]))
import config

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# VADER initialisation (lazy to avoid import errors if not installed)
# ---------------------------------------------------------------------------

_vader_analyzer = None


def _get_vader():
    """Lazily load the VADER sentiment analyzer."""
    global _vader_analyzer
    if _vader_analyzer is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader_analyzer = SentimentIntensityAnalyzer()
        except ImportError:
            raise ImportError(
                "vaderSentiment is required. Install it with: pip install vaderSentiment"
            )
    return _vader_analyzer


def _score_headline(text: str) -> float:
    """Score a single headline string with VADER compound score.

    Args:
        text: Headline or short text string.

    Returns:
        VADER compound score in [-1, 1]. Positive values indicate
        positive sentiment; negative values indicate negative sentiment.
    """
    analyzer = _get_vader()
    return float(analyzer.polarity_scores(text)["compound"])


# ---------------------------------------------------------------------------
# News sentiment from yfinance
# ---------------------------------------------------------------------------

def _fetch_yf_news_scores(ticker: str) -> list[float]:
    """Fetch recent news headlines via yfinance and score with VADER.

    Args:
        ticker: Ticker symbol.

    Returns:
        List of VADER compound scores for all retrieved headlines.
        Empty list if no news is available.
    """
    try:
        obj = yf.Ticker(ticker)
        news_items = obj.news or []
        scores = []
        for item in news_items:
            title = item.get("title", "")
            if title:
                scores.append(_score_headline(title))
        return scores
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Simulation fallback
# ---------------------------------------------------------------------------

def _simulate_sentiment_scores(
    tickers: list[str],
    weekly_index: pd.DatetimeIndex,
    seed: int,
) -> pd.DataFrame:
    """Simulate weekly sentiment scores for demonstration.

    **SIMULATED DATA** — This is a fallback for historical back-tests.
    Real sentiment data would come from a news API or licensed data vendor.

    Scores are generated as:

    - A small autocorrelated component (momentum in sentiment).
    - Zero-mean Gaussian noise.
    - Occasional positive/negative spikes (simulating news events).

    Args:
        tickers: List of ticker symbols.
        weekly_index: pd.DatetimeIndex of week-end dates.
        seed: Random seed.

    Returns:
        pd.DataFrame (weekly × tickers), values in roughly [-0.5, 0.5].
    """
    rng = np.random.default_rng(seed)
    n = len(weekly_index)
    result: dict[str, np.ndarray] = {}

    for ticker in tickers:
        # AR(1) sentiment process
        ar_coef = 0.4
        noise_std = 0.12
        scores = np.zeros(n)
        scores[0] = rng.normal(0, noise_std)
        for t in range(1, n):
            scores[t] = ar_coef * scores[t - 1] + rng.normal(0, noise_std)

        # Occasional event spikes (1–2% of weeks)
        spike_mask = rng.random(n) < 0.015
        scores[spike_mask] += rng.choice([-0.5, 0.5], size=spike_mask.sum())
        scores = np.clip(scores, -1, 1)
        result[ticker] = scores

    df = pd.DataFrame(result, index=weekly_index)
    df.index.name = "week_end"
    return df


# ---------------------------------------------------------------------------
# Public API: news sentiment
# ---------------------------------------------------------------------------

def fetch_news_sentiment(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    use_simulation_fallback: bool = True,
    seed: int = 44,
) -> pd.DataFrame:
    """Fetch or simulate weekly average news sentiment scores for each ticker.

    **Approach (real data)**:
    1. For each ticker, call yfinance ``.news`` to retrieve recent headlines.
    2. Score each headline using VADER compound score ([-1, 1]).
    3. Average scores per week.

    **Limitation**: yfinance ``.news`` only provides *recent* headlines
    (typically last 30–90 days), not historical time series. For a full
    historical back-test (2018–2024), the simulation fallback is used.

    **SIMULATED DATA NOTE**: When ``use_simulation_fallback=True``, weekly
    historical scores are simulated as an AR(1) process with occasional
    spikes. This is clearly labeled in notebook outputs.

    Args:
        tickers: List of ticker symbols. Defaults to ``config.SENTIMENT_TICKERS``.
        start: Start date string ``'YYYY-MM-DD'``. Defaults to
            ``config.DATE_START``.
        end: End date string ``'YYYY-MM-DD'``. Defaults to ``config.DATE_END``.
        use_simulation_fallback: If True (default), use simulation for
            historical periods where live news data is unavailable.
        seed: Random seed for simulation.

    Returns:
        pd.DataFrame (weekly DatetimeIndex, columns = tickers),
        values = average VADER compound score in [-1, 1].
    """
    tickers = tickers or config.SENTIMENT_TICKERS
    start = start or config.DATE_START
    end = end or config.DATE_END

    weekly_index = pd.date_range(start=start, end=end, freq="W-FRI")

    # ------ Attempt to fetch real recent scores from yfinance ---------------
    real_scores: dict[str, float] = {}
    for ticker in tqdm(tickers, desc="Fetching news sentiment", unit="ticker"):
        scores = _fetch_yf_news_scores(ticker)
        if scores:
            real_scores[ticker] = float(np.mean(scores))
        time.sleep(0.1)  # be polite to yfinance

    # For the back-test date range, we must fall back to simulation
    if use_simulation_fallback:
        sentiment_df = _simulate_sentiment_scores(tickers, weekly_index, seed=seed)

        # Anchor the most-recent row to any real scores we obtained
        if real_scores:
            last_idx = sentiment_df.index[-1]
            for ticker, score in real_scores.items():
                if ticker in sentiment_df.columns:
                    # Blend: real score for last week, rest is simulation
                    sentiment_df.loc[last_idx, ticker] = score
    else:
        # Without simulation: only the most recent week has data; fill NaN
        recent_scores = pd.DataFrame(
            {ticker: [score] for ticker, score in real_scores.items()},
            index=[weekly_index[-1]],
        )
        sentiment_df = recent_scores.reindex(weekly_index)

    sentiment_df.index.name = "week_end"
    return sentiment_df[tickers]


# ---------------------------------------------------------------------------
# Public API: Reddit WSB mentions (simulated)
# ---------------------------------------------------------------------------

def compute_reddit_wsb_mentions(
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    seed: int = 45,
) -> pd.DataFrame:
    """Simulate weekly Reddit WallStreetBets mention counts for each ticker.

    **SIMULATED DATA** — Real Reddit mention data would be sourced from:

      - Reddit API (PRAW library, requires OAuth credentials)
      - Pushshift.io archive (historical Reddit data)
      - Thinknum Alternative Data

    The simulation models:

    1. A ticker-specific base mention rate (proportional to brand popularity).
    2. Earnings-date spikes (+200% to +400% in the announcement week).
    3. Occasional viral meme-stock surges (random spikes).
    4. Negative-binomial noise (overdispersed, as real mention counts are).

    Args:
        tickers: List of ticker symbols. Defaults to ``config.SENTIMENT_TICKERS``.
        start: Start date string ``'YYYY-MM-DD'``.
        end: End date string ``'YYYY-MM-DD'``.
        seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame (weekly DatetimeIndex, columns = tickers),
        values = estimated weekly mention counts (integers).
    """
    tickers = tickers or config.SENTIMENT_TICKERS
    start = start or config.DATE_START
    end = end or config.DATE_END

    rng = np.random.default_rng(seed)
    weekly_index = pd.date_range(start=start, end=end, freq="W-FRI")
    n_weeks = len(weekly_index)

    # Ticker-specific base mention rate (mentions/week)
    # Meme-stock era (2021) tickers get higher base; others are quieter
    base_mentions: dict[str, float] = {
        "WMT": 80, "TGT": 90, "COST": 60, "HD": 50, "LOW": 40,
        "AMZN": 250, "DG": 30, "DLTR": 35, "KR": 25, "BBY": 55,
        "SBUX": 110, "MCD": 95, "NKE": 140, "ROST": 45, "TJX": 40,
        "AAPL": 400, "TSLA": 800, "NFLX": 200, "DIS": 220, "META": 350,
    }

    result: dict[str, np.ndarray] = {}

    for ticker in tickers:
        base = base_mentions.get(ticker, 50)

        # Overdispersed (negative-binomial-like) base noise
        counts = rng.negative_binomial(n=5, p=5 / (5 + base), size=n_weeks).astype(float)
        counts = counts + base * 0.5  # shift up to base level

        # Meme-stock surge windows (random 2–4 week spikes, 1–2 per year)
        n_years = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25
        n_surges = int(rng.poisson(lam=1.5 * n_years))
        for _ in range(n_surges):
            surge_start = rng.integers(0, max(1, n_weeks - 4))
            surge_len = rng.integers(2, 5)
            surge_mult = rng.uniform(3, 8)
            counts[surge_start : surge_start + surge_len] *= surge_mult

        # Quarterly earnings spikes (approximately every 13 weeks)
        earnings_weeks = range(12, n_weeks, 13)
        for ew in earnings_weeks:
            if ew < n_weeks:
                spike = rng.uniform(2.0, 4.5)
                counts[ew] = counts[ew] * spike

        result[ticker] = np.clip(counts, 0, None)

    mentions_df = pd.DataFrame(result, index=weekly_index)
    mentions_df.index.name = "week_end"
    mentions_df = mentions_df[tickers]
    return mentions_df
