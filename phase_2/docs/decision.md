# Phase 2 Engineering Decisions

## 2026-02-03: Daily OHLCV Aggregation Implementation

**What**: Built `scripts/01_aggregate_to_daily.py` using Polars for performance

**Why**: 
- Regime models need daily frequency (1-min too high-frequency, too noisy)
- Daily bars preserve intraday range info (high/low) while reducing dimensionality

**Result**: 
- Processed 13 assets successfully
- Total daily rows created: 24813
- Missing files: 518 (pre-listing dates, expected)
- Performance: 15.0s (1.2s per asset)
- All OHLC consistency validations passed

**Technical choices**:
- Used Polars instead of Pandas (faster for this operation)
- Loads all 1-min files into memory, then aggregates (works with current data size)
- Validation checks: OHLC consistency, duplicate dates, missing candles

**Decision**: KEEP. Aggregation works correctly, ready for feature engineering.

**Issues encountered**:
- Missing files for assets before Binance listing dates (handled with try/except)
- Had to drop `ts_utc` column (redundant with `ts`)

**Next action**: Feature engineering (`02_engineer_features.py`)

# Phase 2 Engineering Decisions

## 2025-02-07: Feature Selection for Prototype
**What**: Selected 11-12 features across 5 categories for initial prototype
**Why**: Need regime-relevant features without redundancy
**Features chosen**:
  - Volatility: realized_vol (4 windows), parkinson_vol, garman_klass_vol
  - Momentum: momentum_20d, momentum_50d, close_normalized
  - Volume: volume_normalized
  - Cross-Asset: pca_pc1_explained_variance, avg_pairwise_correlation
  - Candidate: returns_skewness_30d, returns_kurtosis_30d
**Skipped**: ATR (likely corr>0.9 with realized_vol), rolling_correlation/beta (redundant with avg correlation), log_return (redundant with momentum)
**Decision**: PENDING - will prototype and test correlation matrix
**Next action**: Notebook prototype on BTC data (2024-01-01 to 2024-01-31)

## 2025-02-19: Feature Engineering Prototype - BTC Single-Asset Features

**What**: Prototyped 12 single-asset features on 91-day BTC sample (2025-09-30 to 2025-12-29)

**Features Calculated**:
- **Volatility (6)**: realized_vol_5d, 10d, 20d, 60d, parkinson_vol, garman_klass_vol
- **Momentum (3)**: momentum_20d, momentum_50d, close_normalized
- **Volume (1)**: volume_normalized
- **Candidate (2)**: returns_skewness_30d, returns_kurtosis_30d

**Results**:
- ✅ All volatility features positive (range: 0.07 - 0.82 annualized)
- ✅ Momentum features reasonable (-6% to +3%)
- ✅ NaN counts match window sizes (5d → 5 NaNs, 20d → 20 NaNs)
- ⚠️  close_normalized: 91 NaNs (needs 200-day window, only have 91 days)
  - **Decision**: Keep feature, will work in production with full data

**Validation**:
- No negative volatilities ✅
- No unexpected NaN patterns ✅
- Feature ranges align with BTC market behavior ✅

**Skipped**:
- Cross-asset features (need multiple assets)
- Time-based splitting (need full date range)

**Decision**: KEEP all features - formulas validated, ready for production

**Time spent**: ~2 hours (including debugging parentheses/formula errors)

**Next action**: 
- Tomorrow: Build production script `02_engineer_features.py`
- Loop all 14 assets
- Stack to long format
- Add cross-asset features (PCA, avg correlation)
- Time splits (train/val/test/holdout)
- Save 4 parquet files

## 2025-02-21: Production Pipeline Architecture - Feature Engineering Workflow

**What**: Defined the correct workflow order for Phase 2 production script (02_engineer_features.py)

**Why**: Need to respect feature dependencies and avoid look-ahead bias

**Workflow Order**:
1. Load ALL 14 assets (full date range 2020-2025)
2. Calculate single-asset features for each asset
3. Stack to long format [date, ticker, feature1, feature2, ...]
4. Calculate cross-asset features (correlations, PCA, beta)
5. Time-based splits (train/val/test/holdout)
6. Save 4 parquet files

**Logical Reasoning**:
- **Single-asset features** only depend on that asset's own data → calculate per asset first
- **Cross-asset features** require multiple assets simultaneously → must stack first
- **Time splits** come AFTER features to preserve rolling window context across boundaries
- **Splitting first** (Phase 1 approach) is valid for independent splits but loses context

**Comparison to Phase 1**:
- Phase 1: Split-first approach (splits were already provided)
- Phase 2: Feature-first approach (we control the full pipeline)
- Phase 2 preserves rolling context (e.g., realized_vol_20d at start of val period uses last 20 days of train)

**Key Insight**: Dependencies dictate order
- Single-asset → no cross-asset needed
- Cross-asset → needs stacked data
- Splits → needs completed features

**Decision**: KEEP this workflow order for 02_engineer_features.py

**Next action**: 
- Add 03.5_select_features.py to pipeline (feature selection)
- Workflow becomes: 01 → 02 → 03 → 03.5 → 04/05/06

---

## 2026-02-21: Feature Selection as Separate Pipeline Stage

**What**: Decided to create 03.5_select_features.py as separate script (not inside 04_train_vol_regime.py)

**Why**: Separation of concerns - feature selection deserves its own stage

**Benefits**:
- Reusable: Can rerun selection without reengineering features
- Inspectable: Review selected features before training
- Modular: Each script does ONE thing well
- Faster iteration: Models train only on selected features

**Input**: 
- data/features/train_features_2020_2022.parquet (all 30+ features)
- data/features/train_labels_2020_2022.parquet (regime labels from 03)

**Output**:
- data/features/selected_features_vol.json (5 features for vol LSTM)
- data/features/selected_features_trend.json (4 features for trend LSTM)
- data/features/selected_features_cross.json (all cross-asset features)
- data/features/feature_selection_report.md (correlation matrix, MI scores)

**Methods** (from features.yaml):
1. Correlation analysis: Drop features with corr > 0.9
2. Mutual information: Rank by MI with target label
3. (Optional) Ablation study: Test importance by removal

**Decision**: KEEP as separate script - industry best practice

**Time saved**: Not estimated yet (prototype first)

**Next action**: Build 02_engineer_features.py (tomorrow), then 03.5 after regime labeling works

# Decision Log — Phase 2 Feature Engineering

## Date
2026-02-22

## Context
Implemented the full Phase 2 feature engineering pipeline for a regime-aware crypto trading system using daily OHLCV aggregates for 13 assets (2020–2025).

## Decisions Made

### 1. Project-Anchored Paths
All file paths are resolved relative to the project root (`base_dir = Path(__file__).resolve().parent.parent`) to ensure scripts run correctly regardless of CWD.

### 2. Feature Engineering Order
Adopted a strict dependency-aware pipeline:
1. Single-asset core features (volatility, momentum, volume)
2. Candidate single-asset features (statistical moments, BB width)
3. Lag features (created only after base features)
4. Stack assets to long format
5. Cross-asset features (correlation, beta, PCA, market metrics)
6. Time-based splits
7. Persist outputs

This preserves rolling-window context and prevents look-ahead bias.

### 3. Functional Design Choice
Used **pure functions operating on DataFrames** instead of feature classes:
- `volatility_core`
- `price_momentum_core`
- `volume_core`
- `candidate_features`

Rationale: clarity, testability, and ease of ablation during feature selection.

### 4. Logging + Assertions Strategy
- Logging used at pipeline-level milestones (asset load, feature calc, stacking, splits, saves).
- Assertions enforce data contracts (required columns, non-empty splits, NaN sanity).
- No verbose logging inside rolling computations to avoid noise and performance degradation.

### 5. Lag Features Policy
Lag features are created explicitly via `shift()` on already-computed features (e.g. `realized_vol_20d_lag1`), never from raw data, ensuring temporal integrity.

### 6. Cross-Asset Feature Scope
Cross-asset features are computed only after stacking all assets and include:
- Rolling correlation and beta to BTC
- Correlation change
- Average pairwise correlation
- PCA PC1 explained variance

Market-level features are broadcast per date to all assets.

## Outcome
The pipeline successfully processes ≥80% of assets, generates all required feature splits, and saves deterministic parquet outputs for training, validation, testing, and holdout periods.

## Status
✅ Completed  
Next step: Feature selection and regime label generation.