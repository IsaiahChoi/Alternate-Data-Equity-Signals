"""
config.py
=========
Central configuration for the alt-data-equity-signal-lab project.

Defines ticker universes for each of the three case studies, the shared
date range, and filesystem paths used across modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root (relative to this file)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Ticker universes
# ---------------------------------------------------------------------------

# Case Study 1 – Satellite / parking-lot vehicle counts
# 10 major US retailers; AMZN is included as a placebo (minimal physical retail).
SATELLITE_TICKERS: list[str] = [
    "WMT",   # Walmart – highest physical footprint
    "TGT",   # Target
    "COST",  # Costco
    "HD",    # Home Depot
    "LOW",   # Lowe's
    "AMZN",  # Amazon – control / placebo (online-first)
    "DG",    # Dollar General
    "DLTR",  # Dollar Tree
    "KR",    # Kroger
    "BBY",   # Best Buy – lower traffic baseline
]

# Case Study 2 – Credit-card transaction spend
# 15 consumer-facing companies (satellite universe + 5 restaurant/apparel/off-price)
TRANSACTION_TICKERS: list[str] = SATELLITE_TICKERS + [
    "SBUX",  # Starbucks
    "MCD",   # McDonald's
    "NKE",   # Nike
    "ROST",  # Ross Stores
    "TJX",   # TJX Companies
]

# Case Study 3 – News / social-media sentiment
# 20 high-profile stocks spanning retail, tech, and consumer
SENTIMENT_TICKERS: list[str] = TRANSACTION_TICKERS + [
    "AAPL",  # Apple
    "TSLA",  # Tesla
    "NFLX",  # Netflix
    "DIS",   # Disney
    "META",  # Meta Platforms
]

# ---------------------------------------------------------------------------
# Date range (inclusive)
# ---------------------------------------------------------------------------
DATE_START: str = "2018-01-01"
DATE_END: str = "2024-12-31"

# ---------------------------------------------------------------------------
# Signal-testing parameters
# ---------------------------------------------------------------------------
N_QUANTILES: int = 5
REBALANCE_FREQ: str = "ME"       # pandas month-end frequency alias
TRANSACTION_COST_BPS: int = 10   # one-way transaction cost in basis points
FORWARD_RETURN_HORIZONS: list[int] = [5, 21, 63]  # trading days

# ---------------------------------------------------------------------------
# Simulation seeds (ensures reproducibility)
# ---------------------------------------------------------------------------
SATELLITE_SEED: int = 42
TRANSACTION_SEED: int = 43
SENTIMENT_SEED: int = 44

# ---------------------------------------------------------------------------
# Paths for cached / intermediate data
# ---------------------------------------------------------------------------
PRICES_CACHE = DATA_DIR / "prices.parquet"
REVENUE_CACHE = DATA_DIR / "quarterly_revenue.parquet"
SATELLITE_CACHE = DATA_DIR / "satellite_traffic.parquet"
TRANSACTION_CACHE = DATA_DIR / "card_spend.parquet"
SENTIMENT_CACHE = DATA_DIR / "news_sentiment.parquet"
MENTIONS_CACHE = DATA_DIR / "wsb_mentions.parquet"

# ---------------------------------------------------------------------------
# Company-specific base parameters used by simulators
# ---------------------------------------------------------------------------

# Satellite: approximate weekly vehicle counts (thousands) at peak capacity.
# Values are illustrative and calibrated to relative store-count / revenue size.
SATELLITE_BASE_TRAFFIC: dict[str, float] = {
    "WMT": 5_000,
    "TGT": 2_800,
    "COST": 2_200,
    "HD":  2_500,
    "LOW": 2_100,
    "AMZN":  150,   # minimal physical; placebo
    "DG":  3_500,
    "DLTR": 2_600,
    "KR":  3_000,
    "BBY":   900,
}

# Transaction: approximate monthly aggregated card spend ($ millions).
# Calibrated loosely to public revenue data; purely for simulation.
TRANSACTION_BASE_SPEND: dict[str, float] = {
    "WMT":  45_000,
    "TGT":   8_000,
    "COST":  14_000,
    "HD":    11_000,
    "LOW":    8_500,
    "AMZN":  35_000,
    "DG":    3_800,
    "DLTR":  3_200,
    "KR":    12_000,
    "BBY":   3_600,
    "SBUX":  2_800,
    "MCD":   4_500,
    "NKE":   3_900,
    "ROST":  3_100,
    "TJX":   4_200,
}
