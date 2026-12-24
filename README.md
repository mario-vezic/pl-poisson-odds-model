# ⚽ Premier League Quantitative Pricing & Calibration Tracker

**[🚀 View Live Interactive Odds & Benchmark App](https://pl-poiss0n-odds-model.streamlit.app/)**

An end-to-end sportsbook pricing pipeline and live weekly dashboard that generates pre-match 1X2 probabilities, fair odds, and dynamic vig-adjusted prices for the English Premier League, benchmarked out-of-sample against sharp market closing lines (Bet365).

---

## 🎯 Project Overview
Rather than relying on a static backtest, this project operates as a live weekly pricing sheet updated prior to every Premier League matchweek:
* **Current Matchweek Sheet:** Publishes expected goal projections (\(\lambda_H, \lambda_A\)), no-vig ("true") probabilities, fair decimal odds, and entropy-scaled bookmaker odds for all upcoming fixtures.
* **Evaluated Audit Archive:** Grades completed matchweeks strictly out-of-sample using **Multi-Class Log-Loss** and **Brier Score**, comparing model calibration directly against vig-removed Bet365 closing odds.

---

## ⚙️ Modeling & Pricing Architecture

### 1. Leakage-Free Feature Engineering
All features for match N are computed strictly from historical matches \(1 \dots N-1\) inside a team-centric long dataframe using `.shift(1)` prior to aggregation:
* **Exponentially Weighted Moving Averages (EWMA):** Overall (`span=10`) and venue-specific Home/Away (`span=6`) rolling averages across goals, half-time goals, expected goals (xG), shots, shots on target, corners, and discipline metrics.
* **Derived Efficiency Ratios:** Rolling shot accuracy (`SoT / Shots`) and finishing variance (`Goals - xG`).
* **Schedule Congestion:** Pre-match `rest_days` and rolling 14-day match density (`matches_last_14d`).
* **Opponent-Adjusted Strength Ratings:** Iterative Elo/xG attack and defensive weakness ratings updated post-match from observed xG residuals.

### 2. Scoreline Distribution & Probability Projection
* **Goal Expectancy:** Separate L2-regularized `PoissonRegressor` pipelines (`StandardScaler` + `PoissonRegressor`) tuned via `TimeSeriesSplit` cross-validation predict expected home and away goals (\(\lambda_H, \lambda_A\)).
* **1X2 Scoreline Matrix:** Goal expectancies are projected onto a 9 × 9 bivariate scoreline probability matrix to derive coherent Home Win, Draw, and Away Win probabilities.

### 3. Dynamic Bookmaker Margin (Vig)
Instead of applying a flat overround, bookmaker margin scales dynamically between **4.0% and 6.5%** based on match uncertainty via normalized Shannon entropy—tightening margins on balanced matchups and widening margins on high-variance fixtures.

---

## 📊 Out-of-Sample Benchmark Evaluation
All completed matchweeks are evaluated chronologically against vig-removed Bet365 closing odds (`B365CH`, `B365CD`, `B365CA`) using proper scoring rules:
* **Multi-Class Log-Loss:** Penalizes overconfident probability misses to evaluate risk-management calibration.
* **Multi-Class Brier Score:** Measures mean squared probability accuracy across all three 1X2 outcomes.
* **Match-Level Loss Differential:** Tracks game-by-game log-loss delta against sharp market closing lines.

---

## 🗂️ Repository Structure
```text
├── app.py                      # Streamlit web application & interactive pricing dashboard
├── requirements.txt            # Python runtime dependencies
├── data/
│   └── predictions_master.csv  # Weekly updated pricing sheet & evaluated match archive
└── README.md                   # Project documentation
```

# ⚠️ Disclaimer

This is a non-commercial data science portfolio project created strictly for statistical modeling and educational demonstration. No wagering services, financial advice, or betting recommendations are provided.
