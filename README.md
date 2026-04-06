# alt-data-equity-signal-lab

A self-contained Python research framework for testing **alternative data** as
predictors of equity fundamentals and returns. Three case studies, each using a
different alt-data source, share a common signal-testing and analytics layer.

---

## Overview

Alternative data — information derived from non-traditional sources such as
satellite imagery, credit-card aggregates, and social-media activity — has
become a primary edge in systematic equity research. This repository implements
a complete research pipeline spanning data simulation, signal construction,
IC-based evaluation, quantile backtesting, and event studies.

---

## Case Studies

### 1. Satellite Imagery — Retail Foot Traffic
Simulates satellite-derived parking-lot vehicle counts for 10 major US
retailers (WMT, TGT, COST, HD, LOW, AMZN, DG, DLTR, KR, BBY). AMZN is
included as a **placebo** (Amazon has minimal physical retail).

Signals tested:
- Year-over-year weekly traffic change (removes seasonality)
- 4-week momentum of YoY change

Real data vendors: Orbital Insight, RS Metrics, Spaceknow, Descartes Labs.

### 2. Credit Card Transactions — Revenue Nowcasting
Simulates monthly aggregated card spend for 15 consumer-facing companies
(the satellite universe + SBUX, MCD, NKE, ROST, TJX).

Signals tested:
- YoY monthly spend change
- Spend Z-score surprise
- Revenue nowcast (OLS regression on first-2-month spend within the quarter)

Real data vendors: Earnest Research, Second Measure (Bloomberg), Affinity
Solutions, Yodlee.

### 3. News & Social Sentiment — Consumer Attention
Simulates (and optionally fetches via yfinance + VADER) weekly news sentiment
and Reddit mention counts for 20 stocks spanning retail, tech, and consumer
(the transaction universe + AAPL, TSLA, NFLX, DIS, META).

Signals tested:
- 4-week sentiment momentum
- Week-over-week sentiment change
- Abnormal mention Z-score (attention signal)

Real data vendors: RavenPack, Refinitiv News Analytics, Bloomberg News,
Tiingo, StockTwits, Pushshift.io.

---

## Data Disclaimer

> **Satellite foot-traffic data and credit-card transaction data in this
> repository are entirely SIMULATED for demonstration and educational purposes.**
> They are generated from public yfinance financial data with calibrated noise,
> seasonality, and trend components designed to exhibit realistic statistical
> properties.
>
> A production implementation would replace the simulation modules with
> licensed feeds from the vendors listed above. The analytics framework
> (signal_tester.py, analytics.py) and notebook structure are production-ready
> and require only a data-source swap.

---

## Project Structure

```
alt-data-equity-signal-lab/
├── README.md
├── requirements.txt
├── config.py                       ← ticker universes, date range, paths
├── src/
│   ├── common/
│   │   ├── data_loader.py          ← yfinance price & revenue fetcher
│   │   ├── signal_tester.py        ← IC, quantile backtest, event study
│   │   └── analytics.py            ← performance stats & plots
│   ├── satellite/
│   │   ├── simulate_traffic.py     ← [SIMULATED] weekly vehicle counts
│   │   └── satellite_signal.py     ← YoY, momentum, monthly resampling
│   ├── transactions/
│   │   ├── simulate_transactions.py← [SIMULATED] monthly card spend
│   │   └── transaction_signal.py   ← YoY, Z-score surprise, nowcast
│   └── sentiment/
│       ├── fetch_sentiment.py      ← VADER scoring + [SIMULATED] history
│       └── sentiment_signal.py     ← momentum, change, attention Z-score
├── notebooks/
│   ├── case_study_1_satellite.ipynb
│   ├── case_study_2_transactions.ipynb
│   ├── case_study_3_sentiment.ipynb
│   └── combined_signal_analysis.ipynb
└── tests/
    ├── test_signal_tester.py
    └── test_simulations.py
```

---

## Quick Start

### 1. Clone and set up

```bash
git clone https://github.com/your-org/alt-data-equity-signal-lab.git
cd alt-data-equity-signal-lab
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the tests

```bash
pytest tests/ -v
```

Expected: all tests pass (simulation tests run offline; IC tests use synthetic data).

### 3. Open the notebooks

```bash
jupyter notebook notebooks/
```

Open in order:
1. `case_study_1_satellite.ipynb`
2. `case_study_2_transactions.ipynb`
3. `case_study_3_sentiment.ipynb`
4. `combined_signal_analysis.ipynb`

Each notebook is self-contained and runs end-to-end. First execution fetches
price and revenue data from yfinance (~5 minutes); subsequent runs use cached
Parquet files.

### 4. Run individual modules

```python
from src.satellite.simulate_traffic import simulate_satellite_traffic
from src.satellite.satellite_signal import compute_traffic_momentum, traffic_to_monthly_signal
import config

traffic = simulate_satellite_traffic(config.SATELLITE_TICKERS, config.DATE_START, config.DATE_END)
momentum = compute_traffic_momentum(traffic, window=4)
monthly_signal = traffic_to_monthly_signal(momentum)
print(monthly_signal.tail())
```

---

## Signal Testing Framework

All three case studies use the same evaluation pipeline from
`src/common/signal_tester.py`:

| Function | Description |
|---|---|
| `compute_ic(signal_df, fwd_return_df)` | Cross-sectional Spearman IC per period |
| `ic_summary(ic_series)` | Mean IC, IC IR, t-stat, hit rate |
| `quantile_backtest(signal_df, fwd_return_df)` | Avg return by signal quintile |
| `long_short_backtest(signal_df, prices)` | Daily long-short P&L series |
| `event_study_around_earnings(signal_df, …)` | Abnormal returns ±N days around earnings |

---

## Key Design Decisions

- **No look-ahead**: signals at date *t* are always tested against returns
  starting at *t + 1* (next-day entry). The `shift(-1)` in `compute_forward_returns`
  enforces this.
- **Cross-sectional signals**: IC is computed cross-sectionally (ranks across
  tickers on each date), not as a time-series correlation.
- **Reproducibility**: all simulations accept a `seed` parameter and use
  `numpy.random.default_rng`. Results are identical given the same seed.
- **Caching**: fetched price and revenue data are saved as Parquet files in
  `data/` to avoid repeated API calls.

---

## References

| Source | Notes |
|---|---|
| Katona, Z., Painter, M., Patatoukas, P., & Zeng, J. (2018). *On the Capital Market Consequences of Alternative Data: Evidence from Outer Space*. | Foundational satellite imagery finance paper |
| Eagle Alpha (2020). *Alternative Data: A Practitioner's Guide*. | Industry overview of alt-data categories and applications |
| Chen, H., De, P., Hu, Y. J., & Hwang, B.-H. (2014). *Wisdom of Crowds: The Value of Stock Opinions Transmitted Through Social Media*. Review of Financial Studies. | Social-media sentiment and returns |
| Loughran, T., & McDonald, B. (2011). *When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks*. Journal of Finance. | NLP sentiment in finance |
| Hutto, C. J., & Gilbert, E. (2014). *VADER: A Parsimonious Rule-Based Model for Sentiment Analysis of Social Media Text*. ICWSM. | VADER sentiment analyzer |
| Second Measure / Bloomberg. *Consumer Transaction Data*. | Aggregated credit-card data vendor |
| Orbital Insight. *Satellite-Derived Geospatial Analytics*. | Satellite data vendor |

---

## License

MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
