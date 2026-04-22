# Crypto Phase 1 — Volatility Forecasting & Portfolio Backtesting

<div align="center">

[![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-2980B9?style=for-the-badge&logo=data:image/png;base64,&logoColor=white)](https://lightgbm.readthedocs.io)
[![Binance](https://img.shields.io/badge/Binance_API-F0B90B?style=for-the-badge&logo=binance&logoColor=black)](https://binance.com)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/Reddit-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

> **[← Master README](../README.md) · [Phase 2 →](../phase_2/README.md)**
>
> **End-to-end quantitative trading pipeline for cryptocurrency markets**
>
> **Headline result:** LightGBM holdout RMSE `0.027338` — best of 3 models.
> Honest finding: **BTC buy-and-hold (+118%) beat every active strategy in 2024.**
> Active strategies won 2025 consolidation (+24.83% vs +20.84% BTC).

---

## What This Project Does

Crypto markets trade 24/7, move 3× faster than equities, and are structurally
dominated by a single reference asset (BTC). This project builds a complete
quantitative pipeline — from raw 1-minute Binance data to backtested portfolio
strategies — and documents the results honestly, including where the ML models
lost to a simple buy-and-hold benchmark.

**Key engineering constraint:** Every design decision had to be explainable and
reproducible. Per-day atomic parquet writes. Deterministic splits. No data leakage
across rolling windows. Holdout touched exactly once.

---

## Quick Numbers

| Metric | Value |
|---|---|
| Data collected | **11.1M rows** (BTC 4.2M · ETH 4.2M · SOL 2.7M) |
| Timespan | 2017–2025 (8 years, 1-minute OHLCV) |
| Engineered features | **28** across 6 categories |
| Models trained | **3** — GARCH(1,1) · HAR-V · LightGBM |
| **LightGBM holdout RMSE** | **0.027338** (winner) |
| HAR-V holdout RMSE | 0.027486 |
| GARCH holdout RMSE | 0.028797 |
| Strategies backtested | **4** — Equal-Weight · Inverse-Vol · Momentum+IV · BTC-Only |
| 2024 best active return | +84.51% (Inverse-Vol) vs **+118.02% BTC-Only** |
| 2025 best active return | **+24.83% (Inverse-Vol)** vs +20.84% BTC-Only |
| Transaction cost model | 0.1% per trade · Monthly rebalancing |

---

## Project Structure

```
crypto/phase_1/
│
├── README.md                          ← You are here
│
├── data/
│   ├── ohlcv/                         ← 1-minute parquet files (read-only)
│   │   ├── BTC-USDT/YYYY-MM-DD.parquet
│   │   ├── ETH-USDT/YYYY-MM-DD.parquet
│   │   └── SOL-USDT/YYYY-MM-DD.parquet
│   ├── processed/                     ← Daily splits (auto-generated)
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   │   └── hold.csv
│   └── features/                      ← Feature matrices (auto-generated)
│       ├── train_features.csv
│       ├── val_features.csv
│       ├── test_features.csv
│       └── hold_features.csv
│
├── src/
│   ├── train_val_test_split.py        ← Step 1: 1-min → daily → splits
│   ├── feature_engineering.py        ← Step 2: 28 features, no leakage
│   ├── model_training.py             ← Step 3: GARCH · HAR-V · LightGBM
│   ├── backtesting.py                ← Step 4: 4 strategies, 2024 test
│   └── holdout_evaluation.py         ← Step 5: 2025 blind holdout
│
├── notebooks/
│   ├── data.ipynb                    ← Steps 1+2 with visuals
│   ├── model_training.ipynb          ← Step 3 with comparisons
│   └── backtesting.ipynb             ← Steps 4+5 with equity curves
│
└── tests/
    ├── conftest.py
    ├── unit/
    │   ├── test_data.py
    │   ├── test_models.py
    │   └── test_backtesting.py
    └── integration/
        └── test_integration.py
```

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              DATA INGESTION  (1-MINUTE)                     │
│  Binance API via ccxt                                       │
│  ├─ Pagination: 1,000 candles/request                       │
│  ├─ Retry logic: 5 attempts, exponential backoff (2^n s)    │
│  ├─ Per-day parquet writes (atomic via mkstemp)             │
│  └─ Validation: 1,440 rows/day · no dups · minute-aligned  │
│  → data/ohlcv/{BTC,ETH,SOL}-USDT/YYYY-MM-DD.parquet        │
└────────────────────────┬────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│           AGGREGATION & SPLITTING                           │
│  train_val_test_split.py                                    │
│  1-min → daily  (open=first · high=max · low=min ·          │
│                  close=last · volume=sum)                   │
│  ├─ Train:   2017-10 → 2022-12  (4,709 daily rows)          │
│  ├─ Val:     2023               (1,095 daily rows)          │
│  ├─ Test:    2024               (1,098 daily rows)          │
│  └─ Hold:    2025-01 → 2025-09  ( 819 daily rows) ← blind   │
└────────────────────────┬────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│           FEATURE ENGINEERING  (28 features)                │
│  feature_engineering.py — computed per-split                │
│  ├─ Price  (6):  log_return · squared · abs · HL range      │
│  ├─ Vol    (9):  RV 5/22/60d · Parkinson · EWM · HAR-V      │
│  ├─ Volume (3):  volume · change · relative                 │
│  ├─ Calendar(3): day_of_week · month · is_weekend           │
│  ├─ Lags   (5):  vol_lag 1/5/22 · sq_ret_lag 1/5           │
│  └─ Cross  (3):  eth_btc_ratio · sol_btc_ratio · corr_btc  │
│  Target: |log_return|.shift(-1)  ← features at t, target t+1│
└────────────────────────┬────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│           MODEL TRAINING                                    │
│  ├─ GARCH(1,1)  — per-ticker · σ²=ω+αε²+βσ²               │
│  ├─ HAR-V       — RV[t+1]=β₀+β₁·RVd+β₂·RVw+β₃·RVm         │
│  └─ LightGBM ✓  — 28 features · n_est=500 · depth=5        │
│  Metrics: RMSE · MAE · QLIKE (volatility standard)         │
└────────────────────────┬────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│           BACKTESTING  (2024) + HOLDOUT (2025)              │
│  ├─ Equal-Weight      1/3 BTC · 1/3 ETH · 1/3 SOL          │
│  ├─ Inverse-Vol       w_i = (1/σ_i) / Σ(1/σ_j)            │
│  ├─ Momentum+IV       Sharpe>0.3 filter → inverse-vol       │
│  └─ BTC-Only          100% BTC buy & hold (benchmark)       │
│  Transaction cost: 0.1% · Monthly rebalancing               │
└─────────────────────────────────────────────────────────────┘
```

---

## Three Phases

### Phase 1 — Data Engineering

Production-grade Binance ingestion with per-day atomic parquet writes.
Each file is written to a temp path first, validated (1,440 rows, no duplicates,
minute-aligned timestamps), then renamed atomically — crash-safe and resumable.

**Key design choice:** Per-day files instead of one monolithic parquet.
At 11.1M rows across 3 tickers, monolithic writes create memory and
concurrency risks. Per-day files allow partial re-ingestion with no
data loss and O(1) lookup by date.

---

### Phase 2 — Feature Engineering

28 features computed per-split to prevent any rolling-window leakage
into validation or test sets.

**Crypto-specific innovation:** Cross-asset features treat BTC as the
reference asset — not a composite index. `sol_btc_ratio` and `corr_with_btc`
ranked #5 and #7 in LightGBM feature importance. This reflects how crypto
markets actually work: BTC dominance is structural, not incidental.

**Calendar features matter:** `day_of_week` ranked #3 in importance (score: 70).
Crypto trades 24/7 but institutional behaviour (Asian open, US close, weekend
retail) creates real weekday patterns. Equal-weighting all days would lose this signal.

---

### Phase 3 — Model Training

Three models trained on 2017–2022, evaluated on four time periods.

| Model | Hold RMSE | Hold MAE | Test→Hold Δ |
|---|---|---|---|
| GARCH(1,1) | 0.028797 | 0.022923 | **−2.3%** (most robust) |
| HAR-V | 0.027486 | 0.020978 | +14.3% |
| **LightGBM** | **0.027338** | **0.020494** | +15.1% |

GARCH's parametric structure made it the most robust to the 2025 regime shift
(consolidation after 2024 bull). LightGBM won on raw RMSE but both ML models
degraded ~15% test→hold. Documented honestly — not cherry-picked.

---

### Phase 4 — Backtesting & Honest Verdict

| Strategy | 2024 Return | 2025 Return |
|---|---|---|
| Equal-Weight | +89.76% | — |
| Inverse-Vol | +84.51% | **+24.83%** |
| Momentum+IV | −0.66% | — |
| **BTC-Only** | **+118.02%** | +20.84% |

**2024 verdict:** BTC buy-and-hold beat every active strategy by 33+ percentage
points. In a bull market with extreme BTC dominance, diversification is a penalty
not a benefit. The momentum filter went too conservative and sat in cash
during the rally — the worst possible outcome.

**2025 verdict:** Active strategies won slightly in the consolidation phase.
Inverse-Vol outperformed BTC-Only by +4 percentage points.

**Overall verdict:** NOT production-ready. The system needs regime detection to
switch between BTC-hold (bull) and active diversification (consolidation)
dynamically. That is Phase 2.

---

## Key Design Decisions

**Per-day atomic parquet writes**
Monolithic files fail silently mid-write. Per-day files with mkstemp + rename
are crash-safe. At 11.1M rows, this is not optional — it is the only safe design.

**Cross-asset features, BTC as reference**
In equities you compare to a composite index (Nifty, S&P). In crypto, BTC *is*
the reference — it dictates altcoin volatility, not the other way around.
`eth_btc_ratio` is a more meaningful signal than `eth_return_vs_basket`.

**Chronological splits, holdout touched once**
No random split. The 2025 holdout was run exactly once after all strategy
decisions were finalised. Any iteration on 2025 results would constitute
look-ahead bias in strategy design.

**Monthly rebalancing only**
Weekly rebalancing costs ~2% of capital annually at 0.1% per trade.
Monthly costs ~0.2%. Same lesson in both this project and Dalal Street Phase 1 —
transaction frequency is often the difference between positive and negative net returns.

---

## How to Run

```bash
# 1. Clone and navigate
cd crypto/phase_1

# 2. Install dependencies
pip install pandas numpy arch lightgbm scikit-learn ccxt pyarrow

# 3. Run pipeline in order
python src/train_val_test_split.py     # 1-min → daily → splits
python src/feature_engineering.py     # 28 features per split
python src/model_training.py          # GARCH · HAR-V · LightGBM
python src/backtesting.py             # 4 strategies · 2024
python src/holdout_evaluation.py      # 2025 blind test (run once)

# 4. Or explore interactively
jupyter notebook notebooks/data.ipynb
jupyter notebook notebooks/model_training.ipynb
jupyter notebook notebooks/backtesting.ipynb

# 5. Run test suite
python -m pytest tests/ -v --tb=short
```

---

## Data

1-minute OHLCV sourced from Binance via the `ccxt` library.
BTC and ETH data available from October 2017. SOL from August 2020.
All data is real market data — no simulation.

| Asset | Rows | Start |
|---|---|---|
| BTC-USDT | 4.2M | 2017-10-01 |
| ETH-USDT | 4.2M | 2017-10-01 |
| SOL-USDT | 2.7M | 2020-08-11 |

---

## About

Final-year CS student in Pune building toward ML engineering roles at
YC-backed startups. This project is part of a two-phase crypto quant system.
Phase 1 proved the regime problem empirically.
[Phase 2](../phase_2/README.md) builds the regime detection system —
now live in paper trading on Binance.

**Other work:**
- 🤗 [`Rushisagar221/dalal-street-financial-llm`](https://huggingface.co/Rushisagar221/dalal-street-financial-llm) — Fine-tuned Llama-3.2-3B for Indian equity analysis
- **Dalal Street RAG** — Five-stage RAG pipeline for fundamental analysis of 11 Indian companies
- **[Crypto Phase 2](../phase_2/README.md)** — Regime detection · LSTM + GNN + PPO · Live Binance paper trading
- **Poker PPO Bot** — Deployed RL agent · FastAPI backend · React frontend

<div align="center">

[![LinkedIn](https://img.shields.io/badge/Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/Follow-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_Models-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/wolf__sage__221-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

*Crypto Phase 1 — Volatility Forecasting & Portfolio Backtesting · BTC · ETH · SOL · 2017–2025*
