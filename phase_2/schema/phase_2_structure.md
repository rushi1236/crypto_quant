# Phase 2 Project Structure

```
phase_2/
│
├── data/                           # All data artifacts (versioned, not in git)
│   ├── ohlcv/                      # Raw 1-minute data from Binance
│   │   ├── BTC-USDT/
│   │   │   ├── 2020-01-01.parquet
│   │   │   └── ...
│   │   └── ETH-USDT/
│   │       └── ...
│   │
│   ├── aggregates/                 # Daily OHLCV (output of aggregate_to_daily.py)
│   │   ├── BTC-USDT_daily.parquet
│   │   ├── ETH-USDT_daily.parquet
│   │   └── ...
│   │
│   ├── features/                   # Engineered features + regime labels
│   │   ├── train_features_2020_2022.parquet
│   │   ├── val_features_2023.parquet
│   │   ├── test_features_2024.parquet
│   │   └── holdout_features_2025.parquet
│   │
│   └── checkpoints/                # Download/training progress tracking
│       ├── download_progress.json
│       └── training_checkpoints/
│           ├── vol_regime_best.pt
│           └── ...
│
├── schema/                         # YAML specifications (living documentation)
│   ├── crypto_phase2.yaml          # Master spec (9-week plan)
│   ├── features.yaml               # Feature universe definition
│   ├── models.yaml                 # Model architectures (hyperparams)
│   └── risk.yaml                   # Risk management rules
│
├── src/                            # Source code (modular, testable)
│   ├── __init__.py
│   │
│   ├── data/                       # Data pipeline modules
│   │   ├── __init__.py
│   │   ├── aggregate.py            # 1-min → daily OHLCV
│   │   ├── feature_engineering.py  # Calculate features
│   │   └── data_validation.py      # Quality checks
│   │
│   ├── regime/                     # Regime detection modules
│   │   ├── __init__.py
│   │   ├── hmm_labeler.py          # HMM regime label generation
│   │   ├── vol_regime_lstm.py      # Vol regime LSTM model
│   │   ├── trend_regime_lstm.py    # Trend regime LSTM model
│   │   └── cross_regime_gnn.py     # Cross-sectional GNN model
│   │
│   ├── meta/                       # Meta-model (PPO agent)
│   │   ├── __init__.py
│   │   ├── ppo_agent.py            # PPO implementation
│   │   ├── trading_env.py          # Gym environment for backtesting
│   │   └── reward_functions.py     # Sortino, Sharpe, custom rewards
│   │
│   ├── execution/                  # Trading execution logic
│   │   ├── __init__.py
│   │   ├── paper_trading.py        # Simulated execution
│   │   ├── live_trading.py         # Real Binance execution
│   │   └── order_manager.py        # Order routing, fills tracking
│   │
│   ├── risk/                       # Risk management
│   │   ├── __init__.py
│   │   ├── position_sizing.py      # Kelly, max position limits
│   │   ├── stop_losses.py          # Stop-loss logic
│   │   └── portfolio_risk.py       # VaR, correlation hedging
│   │
│   ├── llm/                        # LangChain integration (Week 5)
│   │   ├── __init__.py
│   │   ├── sentiment_pipeline.py   # News → sentiment score
│   │   ├── explainability.py       # Trade explanation generator
│   │   └── prompts.py              # LLM prompt templates
│   │
│   └── utils/                      # Shared utilities
│       ├── __init__.py
│       ├── config.py               # Load YAML configs
│       ├── logging.py              # Structured logging
│       └── metrics.py              # Sortino, Sharpe, drawdown calcs
│
├── scripts/                        # Executable scripts (workflow entry points)
│   ├── 01_aggregate_to_daily.py    # Week 1: Data aggregation
│   ├── 02_engineer_features.py     # Week 2: Feature engineering
│   ├── 03_generate_regime_labels.py # Week 2: HMM labeling
│   ├── 04_train_vol_regime.py      # Week 2: Train vol LSTM
│   ├── 05_train_trend_regime.py    # Week 3: Train trend LSTM
│   ├── 06_train_cross_regime.py    # Week 3: Train GNN
│   ├── 07_train_ppo_agent.py       # Week 4: Train PPO meta-model
│   ├── 08_run_paper_trading.py     # Week 6: Paper trading
│   └── 09_run_live_trading.py      # Week 7+: Live trading
│
├── notebooks/                      # Jupyter notebooks (exploration, analysis)
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_regime_visualization.ipynb
│   └── 04_backtest_analysis.ipynb
│
├── tests/                          # Unit tests (pytest)
│   ├── test_aggregate.py
│   ├── test_features.py
│   ├── test_regime_models.py
│   └── test_risk_management.py
│
├── logs/                           # Execution logs (gitignored)
│   ├── aggregation_2025-01-06.log
│   ├── training_2025-01-10.log
│   └── paper_trading_2025-01-20.log
│
├── models/                         # Saved model weights (gitignored)
│   ├── vol_regime_lstm.pt
│   ├── trend_regime_lstm.pt
│   ├── cross_regime_gnn.pt
│   └── ppo_agent.zip
│
├── reports/                        # Generated reports (weekly reviews, analysis)
│   ├── week_2_regime_accuracy.md
│   ├── week_6_paper_trading_results.md
│   └── backtest_comparison.html
│
├── configs/                        # Runtime configurations (per-environment)
│   ├── dev.yaml                    # Development settings
│   ├── paper.yaml                  # Paper trading settings
│   └── live.yaml                   # Live trading settings
│
├── requirements.txt                # Python dependencies
├── .gitignore                      # Ignore data/, logs/, models/
├── README.md                       # Project overview
└── Makefile                        # Common commands (make aggregate, make train, etc.)
```

---

## Design Principles

1. **Schema-driven**: `schema/` holds truth, code implements it
2. **Separation of concerns**: Data, models, execution, risk are separate modules
3. **Workflow clarity**: `scripts/` are numbered entry points (01, 02, 03...)
4. **Reproducibility**: All configs in YAML, all outputs versioned
5. **Progressive complexity**: Simple scripts call modular `src/` functions

---

## Typical Workflow

```bash
# Week 1: Data prep
python scripts/01_aggregate_to_daily.py --config configs/dev.yaml

# Week 2: Feature engineering + regime labeling
python scripts/02_engineer_features.py
python scripts/03_generate_regime_labels.py

# Week 2-3: Train regime models
python scripts/04_train_vol_regime.py --epochs 100
python scripts/05_train_trend_regime.py
python scripts/06_train_cross_regime.py

# Week 4: Train PPO agent
python scripts/07_train_ppo_agent.py --config configs/dev.yaml

# Week 6: Paper trading
python scripts/08_run_paper_trading.py --config configs/paper.yaml

# Week 7+: Live trading
python scripts/09_run_live_trading.py --config configs/live.yaml --capital 15000
```

---

## Why This Structure Works

**For you (developer)**:
- Know exactly where to find things (data in `data/`, models in `src/regime/`)
- Clear workflow (numbered scripts guide you)
- Easy to test (import `src.data.aggregate`, write unit tests)

**For Phase 3 scaling**:
- Add new models → just add to `src/regime/`
- Add new execution logic → just add to `src/execution/`
- Add new assets → data structure already handles it

**For reviewers (Jane Street, YC)**:
- `schema/` documents your thinking
- `scripts/` shows your workflow
- `notebooks/` shows your analysis
- `tests/` shows your rigor

---

## Makefile Example (Optional but Recommended)

```makefile
.PHONY: aggregate features labels train-regimes train-ppo paper live

aggregate:
	python scripts/01_aggregate_to_daily.py

features:
	python scripts/02_engineer_features.py

labels:
	python scripts/03_generate_regime_labels.py

train-regimes:
	python scripts/04_train_vol_regime.py
	python scripts/05_train_trend_regime.py
	python scripts/06_train_cross_regime.py

train-ppo:
	python scripts/07_train_ppo_agent.py

paper:
	python scripts/08_run_paper_trading.py --config configs/paper.yaml

live:
	python scripts/09_run_live_trading.py --config configs/live.yaml
```

Then you just run: `make aggregate`, `make train-regimes`, etc.