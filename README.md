# Crypto Quant

<div align="center">

[![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Binance](https://img.shields.io/badge/Binance_API-F0B90B?style=for-the-badge&logo=binance&logoColor=black)](https://binance.com)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Kali Linux](https://img.shields.io/badge/Kali_Linux-557C94?style=for-the-badge&logo=kali-linux&logoColor=white)](https://kali.org)
[![Paper Trading](https://img.shields.io/badge/Paper_Trading-LIVE-brightgreen?style=for-the-badge)](phase_2/README.md)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/Reddit-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

> **Two-phase quantitative system** | Binance · 13 assets · 2017–2025
>
> Phase 1 proved the problem empirically. Phase 2 builds the solution.

---

## The Central Question

Crypto markets have regimes. In bull markets driven by BTC dominance,
diversification is a penalty — BTC buy-and-hold beat every active strategy
in 2024 by 33+ percentage points. In consolidation, active strategies win —
Inverse-Vol outperformed BTC-only by +4 points in 2025.

**The question Phase 1 answered:** do ML-based volatility forecasts generate
alpha over passive benchmarks?
**The honest answer:** not without regime detection first.

**The question Phase 2 answers:** can a system detect which regime the market
is in — and allocate capital accordingly?
**Current status:** regime detection models trained and validated.
PPO meta-model in live paper trading on Binance.

---

## Two Phases at a Glance

| | Phase 1 | Phase 2 |
|---|---|---|
| **Goal** | Volatility forecasting + backtesting | Regime detection + allocation |
| **Models** | GARCH · HAR-V · LightGBM | HMM · LSTM × 2 · GNN · PPO |
| **Assets** | BTC · ETH · SOL (3) | 13 crypto assets |
| **Framework** | Classical ML | PyTorch + Stable-Baselines3 |
| **Status** | ✅ Complete | 🟢 Paper trading live |
| **Headline** | LightGBM holdout RMSE 0.027 | Vol LSTM 95.78% test accuracy |
| **Honest finding** | BTC +118% beat all active strategies (2024) | Spike recall 0% on post-2022 data |
| **README** | [→ Phase 1](phase_1/README.md) | [→ Phase 2](phase_2/README.md) |

---

## Full System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    RAW DATA (BINANCE)                               │
│  ccxt · 1-minute OHLCV · 13 assets · 2017–2025                     │
│  Per-day atomic parquet writes · crash-safe · resumable             │
└──────────────────────────────┬──────────────────────────────────────┘
                               ↓
╔══════════════════════════════════════════════════════════════════════╗
║                         PHASE 1                                     ║
║  ┌──────────────┐   ┌──────────────┐   ┌──────────────────────┐    ║
║  │  Aggregation │→  │  Features    │→  │  Model Training      │    ║
║  │  1-min→daily │   │  28 signals  │   │  GARCH · HAR-V       │    ║
║  │  4 splits    │   │  no leakage  │   │  LightGBM ✓          │    ║
║  └──────────────┘   └──────────────┘   └──────────┬───────────┘    ║
║                                                    ↓               ║
║                                        ┌──────────────────────┐    ║
║                                        │  Backtesting         │    ║
║                                        │  4 strategies · 2024 │    ║
║                                        │  Holdout 2025 blind  │    ║
║                                        └──────────┬───────────┘    ║
╚═══════════════════════════════════════════════════╪════════════════╝
                    FINDING: strategies are regime-dependent
                               ↓
╔══════════════════════════════════════════════════════════════════════╗
║                         PHASE 2                                     ║
║  ┌──────────────┐   ┌──────────────────────────────────────────┐   ║
║  │  HMM Labels  │→  │  Regime Detection                        │   ║
║  │  Vol · Trend │   │  LSTM-Vol  → 4 vol regimes               │   ║
║  │  Cross       │   │  LSTM-Trend→ 5 trend regimes             │   ║
║  └──────────────┘   │  GNN-Cross → 3 cross regimes             │   ║
║                      └──────────────────┬───────────────────────┘   ║
║                                         ↓                           ║
║                      ┌──────────────────────────────────────────┐   ║
║                      │  PPO Meta-Model                          │   ║
║                      │  State: regime probs + portfolio metrics │   ║
║                      │  Action: capital weights [14 dims]       │   ║
║                      │  Reward: Sortino - turnover - drawdown   │   ║
║                      └──────────────────┬───────────────────────┘   ║
║                                         ↓                           ║
║                      ┌──────────────────────────────────────────┐   ║
║                      │  Binance Paper Trading (LIVE)            │   ║
║                      │  run_paper_trading.py                    │   ║
║                      │  configs/paper.yaml                      │   ║
║                      └──────────────────────────────────────────┘   ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

## Honest Results — Both Phases

### Phase 1

| Strategy | 2024 | 2025 |
|---|---|---|
| Inverse-Vol | +84.51% | **+24.83%** |
| Equal-Weight | +89.76% | — |
| Momentum+IV | −0.66% | — |
| **BTC-Only (benchmark)** | **+118.02%** | +20.84% |

**Verdict:** BTC buy-and-hold beat every active strategy in 2024 by 33+ points.
Active strategies won slightly in the 2025 consolidation phase.
Phase 1 is not production-ready without regime conditioning.

### Phase 2

| Model | Test Accuracy | Holdout Accuracy | Honest Note |
|---|---|---|---|
| Vol LSTM | 95.78% | 94.70% | Spike recall 0% — spike regime absent post-2022 |
| Trend LSTM | 24.6% | 29.4% | Regime non-stationarity — train ≠ test regime |
| Cross GNN | 93.17% | 80.72% | Distribution shift — divergent regime vanished 2025 |
| PPO Agent | Sortino 0.5052 (val) | Sortino −0.1508 | Peak at step 80k, policy collapse documented |

**PPO holdout context:** BTC-only holdout Sortino was −0.6887.
Equal-weight was −0.7295. PPO lost less than both benchmarks in a down market.

---

## Navigate

| | |
|---|---|
| 📁 [Phase 1 README](phase_1/README.md) | Volatility forecasting · GARCH · HAR-V · LightGBM · backtesting |
| 📁 [Phase 2 README](phase_2/README.md) | Regime detection · LSTM · GNN · PPO · live paper trading |

---

## About

Final-year CS student in Pune building toward ML engineering roles at
YC-backed startups. This two-phase crypto quant system is the quantitative
trading component of a longer-term goal: a solo prop desk, then a quant firm.

**Other projects:**
- 🤗 [`Rushisagar221/dalal-street-financial-llm`](https://huggingface.co/Rushisagar221/dalal-street-financial-llm) — Fine-tuned Llama-3.2-3B for Indian equity analysis. Citation rate 0% → 100%.
- **Dalal Street RAG** — Five-stage RAG pipeline for fundamental analysis of 11 Indian companies
- **Poker PPO Bot** — Deployed RL agent · FastAPI · React · three difficulty levels

<div align="center">

[![LinkedIn](https://img.shields.io/badge/Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/Follow-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_Models-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/wolf__sage__221-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

*Crypto Quant · Phase 1 complete · Phase 2 paper trading live · Pune, India*
