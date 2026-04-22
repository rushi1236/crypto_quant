# Crypto Phase 2 — Regime Detection & Portfolio Allocation

<div align="center">

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Binance](https://img.shields.io/badge/Binance_API-F0B90B?style=for-the-badge&logo=binance&logoColor=black)](https://binance.com)
[![Kali Linux](https://img.shields.io/badge/Kali_Linux-557C94?style=for-the-badge&logo=kali-linux&logoColor=white)](https://kali.org)
[![Paper Trading](https://img.shields.io/badge/Paper_Trading-LIVE-brightgreen?style=for-the-badge)](scripts/run_paper_trading.py)
[![Phase 1](https://img.shields.io/badge/←_Phase_1-grey?style=for-the-badge)](../phase_1/README.md)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/Reddit-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

> **[← Master README](../README.md) · [← Phase 1](../phase_1/README.md)**
>
> Phase 1 showed volatility forecasting alone cannot generate alpha without
> knowing what regime the market is in. Phase 2 builds the regime detection
> system and a PPO meta-model that allocates capital based on detected regime.
>
> **Status: live paper trading on Binance** via `run_paper_trading.py`

---

## Quick Numbers

| Model | Test | Holdout | Honest Note |
|---|---|---|---|
| **Vol LSTM** | **95.78%** | 94.70% | Spike recall 0% — spike absent post-2022 |
| **Trend LSTM** | 24.6% | 29.4% | Regime non-stationarity — documented |
| **Cross GNN** | **93.17%** | 80.72% | Distribution shift — divergent vanished 2025 |
| **PPO Agent** | Sortino 0.5052 | Sortino −0.1508 | Peak step 80k · policy collapse documented |

> PPO holdout context: BTC-only holdout Sortino −0.6887. Equal-weight −0.7295.
> PPO lost less than both benchmarks in a down market.

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                  PHASE 1 OUTPUT (feeds Phase 2)                     │
│  daily OHLCV · 13 assets · 2017–2025                                │
│  data/ohlcv/ → aggregate_to_daily.py → data/aggregates/            │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 1 — FEATURE ENGINEERING                                      │
│  engineer_features.py → data/features/                             │
│  select_features.py   → data/features_with_hmm/                    │
│  ├─ Vol features: RV 5/20/60d · GARCH σ · HAR-V components         │
│  ├─ Trend features: ROC · momentum · skewness · normalized close    │
│  ├─ Cross features: avg pairwise correlation · BTC dominance        │
│  └─ Feature selection: SHAP + correlation analysis                  │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 2 — REGIME LABELING (HMM)                                    │
│  generate_regime_labels.py                                          │
│  ├─ Vol HMM:   GaussianHMM(4 states) on realized_vol_20d           │
│  │             GMM init → Baum-Welch → Viterbi decoding             │
│  │             → {low_vol · med_vol · high_vol · spike}            │
│  ├─ Trend HMM: GaussianHMM(5 states) on forward_30d_return         │
│  │             → {strong_bear · weak_bear · sideways ·             │
│  │                weak_bull · strong_bull}                          │
│  └─ Cross:     Threshold-based on avg pairwise correlation          │
│                → {divergent · neutral · convergent}                 │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 3 — REGIME DETECTION (Deep Learning)                         │
│                                                                     │
│  train_vol_regime.py                                                │
│  Input:  [batch, 30, 5]  → 30-day vol feature sequence             │
│  Model:  LSTM(64) + ScaledDotProductAttention + LSTM(32) + Dense   │
│  Output: softmax(4)  → vol regime probabilities                     │
│  Saved:  models/vol_regime_lstm.pt                                  │
│                                                                     │
│  train_trend_regime.py                                              │
│  Input:  [batch, 30, 6]  → 30-day trend feature sequence           │
│  Model:  LSTM(64) + Attention + LSTM(32) + Dense                   │
│  Output: softmax(5)  → trend regime probabilities                   │
│  Saved:  models/trend_regime_lstm.pt                                │
│                                                                     │
│  train_cross_regime.py                                              │
│  Input:  13 nodes × 4 features + cosine similarity edges           │
│  Model:  MeanGraphConv(32) → MeanGraphConv(16) → GlobalPool        │
│  Output: softmax(3)  → cross regime probabilities                   │
│  Saved:  models/cross_regime_gnn.pt                                 │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  STAGE 4 — PORTFOLIO ALLOCATION (PPO)                               │
│  train_ppo_agent.py                                                 │
│  State:  [25] → vol probs(4) + trend probs(5) + cross probs(3)     │
│                  + portfolio metrics(13)                            │
│  Action: [14] → cash fraction + 13 asset weights                   │
│  Reward: Sortino ratio − turnover penalty − drawdown penalty        │
│  Policy: MLP [128 → 128 → 64]                                       │
│  Peak:   Sortino 0.5052 at step 80,000 ← best checkpoint saved     │
│  Saved:  models/ppo_agent_best.zip                                  │
└──────────────────────────┬──────────────────────────────────────────┘
                           ↓
┌─────────────────────────────────────────────────────────────────────┐
│  LIVE PAPER TRADING                                                 │
│  run_paper_trading.py --config configs/paper.yaml                  │
│  Binance testnet · weekly rebalancing · real-time regime detection  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
phase_2/
│
├── README.md                          ← You are here
├── requirements.txt
│
├── configs/
│   ├── dev.yaml                       ← Development mode
│   ├── paper.yaml                     ← Paper trading (active)
│   └── live.yaml                      ← Live trading (future)
│
├── data/
│   ├── ohlcv/                         ← Daily OHLCV per asset (read-only)
│   ├── aggregates/                    ← Aggregated daily data
│   ├── features/                      ← Engineered features
│   ├── features_with_hmm/             ← Features + HMM labels
│   ├── models/                        ← Training data
│   └── checkpoints/                   ← Training checkpoints
│
├── models/                            ← Trained model artifacts
│   ├── vol_regime_lstm.pt             ← Vol LSTM weights
│   ├── vol_regime_lstm_metadata.json
│   ├── trend_regime_lstm.pt           ← Trend LSTM weights
│   ├── trend_regime_lstm_metadata.json
│   ├── cross_regime_gnn.pt            ← Cross GNN weights
│   ├── cross_regime_gnn_metadata.json
│   ├── ppo_agent_best.zip             ← Best PPO checkpoint (step 80k)
│   ├── ppo_agent.zip                  ← Final PPO checkpoint
│   └── ppo_agent_metadata.json
│
├── scripts/
│   ├── aggregate_to_daily.py          ← Step 1: 1-min → daily OHLCV
│   ├── engineer_features.py           ← Step 2: feature engineering
│   ├── select_features.py             ← Step 3: SHAP + correlation selection
│   ├── generate_regime_labels.py      ← Step 4: HMM labeling
│   ├── train_vol_regime.py            ← Step 5a: LSTM vol regime
│   ├── train_trend_regime.py          ← Step 5b: LSTM trend regime
│   ├── train_cross_regime.py          ← Step 5c: GNN cross regime
│   ├── train_ppo_agent.py             ← Step 6: PPO meta-model
│   ├── run_paper_trading.py           ← Step 7: live paper trading
│   └── run_live_trading.py            ← Step 8: live trading (future)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_regime_visualization.ipynb
│   ├── 04_backtest_analysis.ipynb
│   ├── 05_vol_lstm_analysis.ipynb
│   ├── 06_directional_lstm_analysis.ipynb
│   ├── 07_cross_sectional_gnn_analysis.ipynb
│   └── 08_ppo_meta_model_analys.ipynb
│
├── reports/                           ← Training and evaluation reports
│   ├── vol_regime_accuracy.md         ← Vol LSTM results
│   ├── trend_regime_accuracy.md       ← Trend LSTM results
│   ├── cross_regime_accuracy.md       ← GNN results
│   └── ppo_agent_performance.md       ← PPO results
│
├── schema/                            ← Technical specifications
│   ├── crypto_phase2.yaml             ← Master spec
│   ├── phase_2_structure.md           ← Pipeline structure
│   ├── regime_labeling.yaml           ← HMM spec
│   ├── regime_models.yaml             ← LSTM + GNN spec
│   ├── ppo_meta_model.yaml            ← PPO spec
│   ├── models.yaml                    ← Model registry
│   ├── features.yaml                  ← Feature definitions
│   ├── feature_engineering_guide.md
│   ├── hmm_regime_guide.md
│   ├── aggregate.yaml
│   └── risk.yaml
│
├── docs/
│   ├── decision.md                    ← Architecture decisions log
│   ├── learning_journal.md            ← Development notes
│   └── rules.md                       ← Trading rules
│
├── logs/                              ← Training logs per component
│   ├── vol_regime.log
│   ├── trend_regime.log
│   ├── cross_regime.log
│   ├── ppo_agent.log
│   └── ...
│
└── tests/                             ← 12 test files
    ├── test_aggregate.py
    ├── test_features.py
    ├── test_regime_labeling.py
    ├── test_regime_labels.py
    ├── test_regime_models.py
    ├── test_risk_management.py
    ├── test_select_features.py
    ├── test_train_cross_regime.py
    ├── test_train_ppo_agent.py
    ├── test_train_trend_regime.py
    ├── test_train_vol_regime.py
    └── test_features.py
```

---

## Four Stages

### Stage 1 — Data & Feature Engineering

`aggregate_to_daily.py` → `engineer_features.py` → `select_features.py`

Daily aggregation from 1-minute OHLCV. Three feature groups built independently
per regime model to prevent leakage between the three detection tasks.

Feature selection via SHAP importance + correlation analysis. Features with
pairwise correlation > 0.85 collapsed to the higher-SHAP representative.

**Vol features (5 selected):** realized_vol_20d · GARCH_sigma · HAR_daily ·
HAR_weekly · vol_ratio

**Trend features (6 selected):** rate_of_change · close_normalized ·
momentum_50d · return_skewness_30d · trend_strength · volume_trend

**Cross features (4 selected):** avg_pairwise_corr · BTC_dominance ·
vol_dispersion · corr_stability

---

### Stage 2 — HMM Regime Labeling

`generate_regime_labels.py`

GaussianHMM fitted with GMM initialization for stability.
Viterbi decoding produces temporally consistent regime sequences.
Threshold-based labeling for cross-sectional regime (directly observable,
no hidden state needed).

**Why GMM initialization:** random initialization leads to HMM state collapse.
GMM pre-clusters the data so Baum-Welch starts from a good position.

**Why Viterbi not posterior:** posterior picks the best state per timestep
independently. Viterbi picks the best sequence globally — respects transition
probabilities, prevents single-day regime flips that create noisy labels.

---

### Stage 3 — Regime Detection (Deep Learning)

`train_vol_regime.py` · `train_trend_regime.py` · `train_cross_regime.py`

**Vol and Trend LSTMs:**
30-day sliding window sequences. LSTM(64) with ScaledDotProductAttention
(learnable query vector, scale = d_k^{-0.5}) feeding into LSTM(32).
Last hidden state → Dense classification head.

Attention finding: lag 29 (oldest day) receives disproportionate weight
versus the otherwise clean exponential decay. Hypothesis: model compares
current vol level to start of current vol cycle to classify regime direction.

**Cross GNN:**
PyTorch Geometric was unavailable. Implemented MeanGraphConv from scratch
using batched matrix multiplication — mathematically equivalent to GraphSAGE
mean aggregation.

```python
# MeanGraphConv core operation
degree = adjacency.sum(dim=-1, keepdim=True).clamp(min=1e-6)
aggregated = torch.bmm(adjacency, x) / degree
out = self.linear(aggregated) * mask.unsqueeze(-1)
```

Edge weights: cosine similarity over cross features (proxy for pairwise
correlation — actual correlation matrix was not stored).

---

### Stage 4 — PPO Meta-Model & Paper Trading

`train_ppo_agent.py` · `run_paper_trading.py`

PPO with clipped surrogate objective. State combines regime probabilities
from all three detection models plus current portfolio metrics.

```
State [25]:  vol_probs(4) + trend_probs(5) + cross_probs(3)
             + cash_pct + exposure + drawdown + beta
             + herfindahl + days_in_pos + pnl + btc_dominance
             + market_cap_change + funding_rate + volume_change
             + fear_greed + days_since_regime_change

Action [14]: cash_fraction + 13 asset weight adjustments
Reward:      Sortino × 10 − turnover_penalty − drawdown_penalty
```

**Paper trading config** (`configs/paper.yaml`):
Binance testnet · weekly rebalancing · real-time regime detection
· risk limits enforced · all trades logged

---

## Key Results & Honest Failures

### Vol LSTM — The Spike Ghost

Train accuracy 97.93%. Val accuracy 97.93%. Test 95.78%. Holdout 94.70%.
Numbers look excellent. Look at per-class recall:

```
spike recall: 0.0000 across ALL three evaluation splits
```

Spike regime (vol > 100% annualized) only occurred during 2020-2022
COVID crash and 2022 bear market. After that — nothing. Class weight
of 120.6 correctly handles training imbalance but cannot help when
spike has zero instances in evaluation data.

**Lesson:** accuracy is the wrong metric for rare-class detection.
Report per-class recall. A class weight addresses training imbalance —
it cannot address evaluation distribution shift.

---

### Trend LSTM — Regime Non-Stationarity

```
Train accuracy:    85.0%
Val accuracy:      33.3%   ← 51.7 point gap
Test accuracy:     24.6%
Holdout accuracy:  29.4%
```

Confusion matrices showed strong-bull and weak-bull recall near zero.
Training data (2020-2022) contained COVID crash + recovery + 2021 bull run.
Test data (2024) contained post-FTX consolidation recovery — different momentum
structure, different autocorrelation, different skewness profile.

This is **regime non-stationarity**, not generic overfitting. The distinction
matters: generic overfitting → regularize. Regime non-stationarity → the
training data did not contain the test regime. No amount of regularization
fixes a data coverage problem.

---

### Cross GNN — 2025 Distribution Shift

```
Train:    98.26%
Val:      97.81%
Test:     93.17%
Holdout:  80.72%  ← significant degradation
```

Holdout confusion matrix: divergent recall = 0.0000.
In 2025, crypto markets entered a prolonged convergent phase — all assets
moved together. Divergent regime, which existed in training data, essentially
vanished from 2025 data.

This is **distribution shift, not model failure.** The model correctly learned
what divergent looks like. The market stopped producing divergent conditions.

---

### PPO — Policy Collapse at Step 80,000

```
Step   10,000: Sortino 0.4730, win_rate 0.577
Step   80,000: Sortino 0.5052, win_rate 0.577  ← PEAK, best checkpoint saved
Step  320,000: Sortino 0.2037, win_rate 0.250
Step  400,000: Sortino −0.005, win_rate 0.077
Step 1,000,000: Sortino ≈ 0, win_rate 0.038    ← degenerate inaction policy
```

Root causes: no early stopping, reward imbalance (turnover penalty easy to
avoid by doing nothing; Sortino reward small and hard to earn). Agent
discovered maximum reward = maximum inaction.

**`ppo_agent_best.zip` is the step 80,000 checkpoint.** All evaluation
results use this checkpoint, not the final checkpoint.

---

## Key Design Decisions

**LSTM not Transformer**
Daily OHLCV data: ~9,648 training sequences (30-day windows).
A Transformer with d_model=64, n_heads=4, n_layers=2 has ~130k parameters.
Parameters-per-example: ~13 — above the threshold for reliable generalization.
LSTM with same hidden dim: ~18k parameters, ~2 per example.
LSTM + attention discovered the non-uniform attention pattern (lag 29 anomaly)
more reliably than Transformer would on this data size.

**MeanGraphConv from scratch**
`torch_geometric` unavailable in environment. Read GraphSAGE paper, implemented
mean aggregation via batched matrix multiplication. Mathematically equivalent
to GraphSAGE mean variant. GNN achieved 93.17% test accuracy on the approximation.

**PPO not CFR**
Counterfactual Regret Minimization is theoretically optimal for the portfolio
allocation problem as a sequential game. Estimated runtime on dual-core laptop:
6-12 days per training run. PPO: hours on same hardware. Optimal in theory ≠
optimal given constraints.

**Three separate model saves**
vol_regime_lstm.pt · trend_regime_lstm.pt · cross_regime_gnn.pt
Each trains independently with its own feature set and label set.
Joint training would create gradient interference — the three tasks have
different feature distributions and different class structures.

---

## How to Run

```bash
# Navigate to phase 2
cd crypto/phase_2

# Install dependencies
pip install -r requirements.txt

# Run pipeline in order (Steps 1-6)
python scripts/aggregate_to_daily.py
python scripts/engineer_features.py
python scripts/select_features.py
python scripts/generate_regime_labels.py
python scripts/train_vol_regime.py
python scripts/train_trend_regime.py
python scripts/train_cross_regime.py
python scripts/train_ppo_agent.py

# Paper trading (Step 7)
python scripts/run_paper_trading.py --config configs/paper.yaml

# Run test suite
python -m pytest tests/ -v --tb=short
```

**Configs:**
```bash
configs/dev.yaml    ← development, faster iterations, smaller data
configs/paper.yaml  ← paper trading on Binance testnet (active)
configs/live.yaml   ← live trading (future — not yet active)
```

---

## Schema & Reports

**Technical specifications:**

| File | Description |
|---|---|
| [`schema/crypto_phase2.yaml`](schema/crypto_phase2.yaml) | Master spec |
| [`schema/phase_2_structure.md`](schema/phase_2_structure.md) | Pipeline structure |
| [`schema/regime_labeling.yaml`](schema/regime_labeling.yaml) | HMM spec |
| [`schema/regime_models.yaml`](schema/regime_models.yaml) | LSTM + GNN spec |
| [`schema/ppo_meta_model.yaml`](schema/ppo_meta_model.yaml) | PPO spec |
| [`schema/features.yaml`](schema/features.yaml) | Feature definitions |
| [`schema/risk.yaml`](schema/risk.yaml) | Risk management rules |
| [`docs/decision.md`](docs/decision.md) | Architecture decisions log |

**Training and evaluation reports:**

| File | Description |
|---|---|
| [`reports/vol_regime_accuracy.md`](reports/vol_regime_accuracy.md) | Vol LSTM — all splits, confusion matrices |
| [`reports/trend_regime_accuracy.md`](reports/trend_regime_accuracy.md) | Trend LSTM — non-stationarity analysis |
| [`reports/cross_regime_accuracy.md`](reports/cross_regime_accuracy.md) | GNN — distribution shift analysis |
| [`reports/ppo_agent_performance.md`](reports/ppo_agent_performance.md) | PPO — policy collapse history |

---

## About

Final-year CS student in Pune building toward ML engineering roles at
YC-backed startups. This regime detection system is the quantitative
trading component of a longer-term goal: a solo prop desk, then a quant firm.

**Other projects:**
- 🤗 [`Rushisagar221/dalal-street-financial-llm`](https://huggingface.co/Rushisagar221/dalal-street-financial-llm) — Fine-tuned Llama-3.2-3B for Indian equity analysis. Citation rate 0% → 100%.
- **Dalal Street RAG** — Five-stage RAG pipeline · 11 Indian companies · 4,118 chunks · 122 unit tests
- **[Crypto Phase 1](../phase_1/README.md)** — Volatility forecasting + backtesting (feeds this project)
- **Poker PPO Bot** — Deployed RL agent · FastAPI backend · React frontend

<div align="center">

[![LinkedIn](https://img.shields.io/badge/Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rushi-sagar-873b4b251/)
[![X](https://img.shields.io/badge/Follow-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Rushi_Sagar221)
[![HuggingFace](https://img.shields.io/badge/🤗_Models-FFD21E?style=for-the-badge)](https://huggingface.co/Rushisagar221)
[![Reddit](https://img.shields.io/badge/wolf__sage__221-FF4500?style=for-the-badge&logo=reddit&logoColor=white)](https://reddit.com/user/wolf_sage_221)

</div>

---

*Crypto Phase 2 — Regime Detection & Portfolio Allocation · 13 assets · Paper trading live · Pune, India*
