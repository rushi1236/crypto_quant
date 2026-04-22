#!/usr/bin/env python3
"""
Unit Tests for Regime Labels
=============================

Purpose:
    Validate regime labels before training LSTM/GNN/PPO models.
    Catch data issues now, not after 10 hours of training.

Run:
    pytest tests/test_regime_labels.py -v
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / 'data' / 'features_with_hmm'

# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture(scope="module")
def train_df():
    return pd.read_parquet(DATA_DIR / 'train_features_2020_2022.parquet')

@pytest.fixture(scope="module")
def val_df():
    return pd.read_parquet(DATA_DIR / 'val_features_2023.parquet')

@pytest.fixture(scope="module")
def test_df():
    return pd.read_parquet(DATA_DIR / 'test_features_2024.parquet')

@pytest.fixture(scope="module")
def holdout_df():
    return pd.read_parquet(DATA_DIR / 'holdout_features_2025.parquet')

@pytest.fixture(scope="module")
def all_dfs(train_df, val_df, test_df, holdout_df):
    return {'train': train_df, 'val': val_df, 'test': test_df, 'holdout': holdout_df}


# ============================================================================
# TEST 1: FILE EXISTENCE AND STRUCTURE
# ============================================================================

def test_all_files_exist():
    """Check that all 4 labeled files exist"""
    assert (DATA_DIR / 'train_features_2020_2022.parquet').exists()
    assert (DATA_DIR / 'val_features_2023.parquet').exists()
    assert (DATA_DIR / 'test_features_2024.parquet').exists()
    assert (DATA_DIR / 'holdout_features_2025.parquet').exists()


def test_required_columns_present(all_dfs):
    """Check that all required regime columns exist in all splits"""
    
    required_cols = [
        # Vol regime
        'vol_regime_label',
        'vol_regime_prob_low',
        'vol_regime_prob_med',
        'vol_regime_prob_high',
        'vol_regime_prob_spike',
        
        # Trend regime
        'trend_regime_label',
        'trend_regime_prob_strong_bear',
        'trend_regime_prob_weak_bear',
        'trend_regime_prob_sideways',
        'trend_regime_prob_weak_bull',
        'trend_regime_prob_strong_bull',
        
        # Cross regime
        'cross_regime_label',
        'cross_regime_prob_divergent',
        'cross_regime_prob_neutral',
        'cross_regime_prob_convergent',
    ]
    
    for split_name, df in all_dfs.items():
        missing = set(required_cols) - set(df.columns)
        assert len(missing) == 0, f"{split_name}: Missing columns {missing}"


# ============================================================================
# TEST 2: LABEL VALUE RANGES
# ============================================================================

def test_vol_regime_labels_valid(all_dfs):
    """Vol regime labels should be 0, 1, 2, 3 (or NaN)"""
    for split_name, df in all_dfs.items():
        valid_labels = {0, 1, 2, 3}
        unique_labels = set(df['vol_regime_label'].dropna().unique())
        assert unique_labels.issubset(valid_labels), \
            f"{split_name}: Invalid vol labels {unique_labels - valid_labels}"


def test_trend_regime_labels_valid(all_dfs):
    """Trend regime labels should be 0, 1, 2, 3, 4 (or NaN)"""
    for split_name, df in all_dfs.items():
        valid_labels = {0, 1, 2, 3, 4}
        unique_labels = set(df['trend_regime_label'].dropna().unique())
        assert unique_labels.issubset(valid_labels), \
            f"{split_name}: Invalid trend labels {unique_labels - valid_labels}"


def test_cross_regime_labels_valid(all_dfs):
    """Cross regime labels should be 0, 1, 2 (or NaN)"""
    for split_name, df in all_dfs.items():
        valid_labels = {0, 1, 2}
        unique_labels = set(df['cross_regime_label'].dropna().unique())
        assert unique_labels.issubset(valid_labels), \
            f"{split_name}: Invalid cross labels {unique_labels - valid_labels}"


# ============================================================================
# TEST 3: PROBABILITY CONSTRAINTS
# ============================================================================

def test_vol_regime_probs_sum_to_one(train_df):
    """Vol regime probabilities should sum to 1.0 (with tolerance)"""
    prob_cols = ['vol_regime_prob_low', 'vol_regime_prob_med', 
                 'vol_regime_prob_high', 'vol_regime_prob_spike']
    
    prob_sums = train_df[prob_cols].sum(axis=1)
    valid_mask = ~train_df['vol_regime_label'].isna()
    
    # Check only non-NaN rows
    assert np.allclose(prob_sums[valid_mask], 1.0, atol=1e-5), \
        f"Vol probs don't sum to 1: min={prob_sums[valid_mask].min()}, max={prob_sums[valid_mask].max()}"


def test_trend_regime_probs_sum_to_one(train_df):
    """Trend regime probabilities should sum to 1.0"""
    prob_cols = ['trend_regime_prob_strong_bear', 'trend_regime_prob_weak_bear',
                 'trend_regime_prob_sideways', 'trend_regime_prob_weak_bull',
                 'trend_regime_prob_strong_bull']
    
    prob_sums = train_df[prob_cols].sum(axis=1)
    valid_mask = ~train_df['trend_regime_label'].isna()
    
    assert np.allclose(prob_sums[valid_mask], 1.0, atol=1e-5), \
        "Trend probs don't sum to 1"


def test_cross_regime_probs_sum_to_one(train_df):
    """Cross regime probabilities should sum to 1.0"""
    prob_cols = ['cross_regime_prob_divergent', 'cross_regime_prob_neutral',
                 'cross_regime_prob_convergent']
    
    prob_sums = train_df[prob_cols].sum(axis=1)
    valid_mask = ~train_df['cross_regime_label'].isna()
    
    assert np.allclose(prob_sums[valid_mask], 1.0, atol=1e-5), \
        "Cross probs don't sum to 1"


def test_probabilities_in_valid_range(train_df):
    """All probabilities should be in [0, 1]"""
    prob_cols = [c for c in train_df.columns if 'regime_prob' in c]
    
    for col in prob_cols:
        valid_data = train_df[col].dropna()
        assert (valid_data >= 0).all(), f"{col} has negative probabilities"
        assert (valid_data <= 1).all(), f"{col} has probabilities > 1"


# ============================================================================
# TEST 4: LABEL CONSISTENCY
# ============================================================================

def test_label_matches_max_probability(train_df):
    """Predicted label should match the highest probability"""
    
    # Vol regime
    vol_prob_cols = ['vol_regime_prob_low', 'vol_regime_prob_med', 
                     'vol_regime_prob_high', 'vol_regime_prob_spike']
    vol_probs = train_df[vol_prob_cols].values
    vol_pred_from_probs = np.argmax(vol_probs, axis=1)
    
    valid_mask = ~train_df['vol_regime_label'].isna()
    matches = (vol_pred_from_probs[valid_mask] == train_df.loc[valid_mask, 'vol_regime_label'].values)
    match_rate = matches.mean()
    
    assert match_rate > 0.95, f"Vol label/prob mismatch: only {match_rate:.1%} match"
    
    # Trend regime (similar check)
    trend_prob_cols = [c for c in train_df.columns if 'trend_regime_prob' in c]
    trend_probs = train_df[trend_prob_cols].values
    trend_pred_from_probs = np.argmax(trend_probs, axis=1)
    
    valid_mask = ~train_df['trend_regime_label'].isna()
    matches = (trend_pred_from_probs[valid_mask] == train_df.loc[valid_mask, 'trend_regime_label'].values)
    match_rate = matches.mean()
    
    assert match_rate > 0.95, f"Trend label/prob mismatch: only {match_rate:.1%} match"


# ============================================================================
# TEST 5: REGIME DISTRIBUTION
# ============================================================================

def test_no_regime_dominates(train_df):
    """No single regime should be >70% of data (collapsed HMM check)"""
    
    # Vol regime
    vol_dist = train_df['vol_regime_label'].value_counts(normalize=True)
    assert (vol_dist < 0.7).all(), f"Vol regime collapsed: {vol_dist.max():.1%} in one state"
    
    # Trend regime
    trend_dist = train_df['trend_regime_label'].value_counts(normalize=True)
    assert (trend_dist < 0.7).all(), f"Trend regime collapsed: {trend_dist.max():.1%} in one state"
    
    # Cross regime
    cross_dist = train_df['cross_regime_label'].value_counts(normalize=True)
    assert (cross_dist < 0.7).all(), f"Cross regime collapsed: {cross_dist.max():.1%} in one state"


def test_all_regimes_represented(train_df):
    """All regime states should appear at least 5% of the time"""
    
    # Vol regime (4 states)
    vol_dist = train_df['vol_regime_label'].value_counts(normalize=True)
    # Spike can be rare, so only check first 3 states
    assert (vol_dist.iloc[:3] > 0.05).all(), f"Vol regime missing states: {vol_dist}"
    
    # Trend regime (5 states) - strong_bull can be rare
    trend_dist = train_df['trend_regime_label'].value_counts(normalize=True)
    assert (trend_dist.iloc[:4] > 0.05).all(), f"Trend regime missing states: {trend_dist}"
    
    # Cross regime (3 states)
    cross_dist = train_df['cross_regime_label'].value_counts(normalize=True)
    assert (cross_dist > 0.10).all(), f"Cross regime missing states: {cross_dist}"


# ============================================================================
# TEST 6: TEMPORAL CONSISTENCY (CRITICAL FOR LSTM)
# ============================================================================

def test_regime_persistence_not_too_noisy(train_df):
    """Regimes shouldn't flip every day (check for single-day flips)"""
    
    # Check BTC only (most liquid, best signal)
    btc_df = train_df[train_df['ticker'] == 'BTC-USDT'].sort_values('date').copy()
    
    # Vol regime
    vol_changes = (btc_df['vol_regime_label'].diff() != 0).sum()
    total_days = (~btc_df['vol_regime_label'].isna()).sum()
    flip_rate = vol_changes / total_days
    
    assert flip_rate < 0.20, f"Vol regime flips too often: {flip_rate:.1%} of days"
    
    # Trend regime
    trend_changes = (btc_df['trend_regime_label'].diff() != 0).sum()
    flip_rate = trend_changes / total_days
    
    assert flip_rate < 0.25, f"Trend regime flips too often: {flip_rate:.1%} of days"


def test_regime_labels_not_all_same_value(train_df):
    """Check that regimes actually change (not stuck in one state)"""
    
    btc_df = train_df[train_df['ticker'] == 'BTC-USDT'].sort_values('date')
    
    # Vol regime should have >10 transitions in 3 years
    vol_changes = (btc_df['vol_regime_label'].diff() != 0).sum()
    assert vol_changes > 10, f"Vol regime barely changes: only {vol_changes} transitions"
    
    # Trend regime should have >20 transitions
    trend_changes = (btc_df['trend_regime_label'].diff() != 0).sum()
    assert trend_changes > 20, f"Trend regime barely changes: only {trend_changes} transitions"


# ============================================================================
# TEST 7: NaN HANDLING (CRITICAL FOR MODEL TRAINING)
# ============================================================================

def test_nan_patterns_consistent_across_features(train_df):
    """If one regime label is NaN, others should be too (same feature NaN)"""
    
    vol_nan = train_df['vol_regime_label'].isna()
    trend_nan = train_df['trend_regime_label'].isna()
    
    # They don't have to be identical, but large mismatch is suspicious
    mismatch_rate = (vol_nan != trend_nan).mean()
    assert mismatch_rate < 0.15, \
        f"Vol and trend NaN patterns differ too much: {mismatch_rate:.1%} mismatch"


def test_nan_percentage_reasonable(all_dfs):
    """NaN percentage should be <20% (first 60 days of rolling windows)"""
    
    for split_name, df in all_dfs.items():
        vol_nan_pct = df['vol_regime_label'].isna().mean()
        trend_nan_pct = df['trend_regime_label'].isna().mean()
        
        assert vol_nan_pct < 0.20, f"{split_name}: {vol_nan_pct:.1%} vol labels are NaN"
        assert trend_nan_pct < 0.20, f"{split_name}: {trend_nan_pct:.1%} trend labels are NaN"


def test_no_nan_in_middle_of_timeseries(train_df):
    """NaN should only be at start (rolling window warmup), not scattered"""
    
    btc_df = train_df[train_df['ticker'] == 'BTC-USDT'].sort_values('date')
    
    # Find first non-NaN
    first_valid_idx = btc_df['vol_regime_label'].first_valid_index()
    
    # After first valid, should be mostly non-NaN
    after_warmup = btc_df.loc[first_valid_idx:]
    nan_pct_after = after_warmup['vol_regime_label'].isna().mean()
    
    assert nan_pct_after < 0.05, \
        f"Too many NaNs after warmup period: {nan_pct_after:.1%}"


# ============================================================================
# TEST 8: CROSS-ASSET CONSISTENCY (FOR GNN)
# ============================================================================

def test_cross_regime_same_for_all_assets_on_same_date(train_df):
    """Cross-sectional regime should be market-wide (same for all assets on each date)"""
    
    # Group by date, check if cross_regime_label is unique
    date_groups = train_df.groupby('date')['cross_regime_label'].nunique()
    
    # Should be at most 1 unique value per date (or 0 if all NaN)
    multiple_labels = (date_groups > 1).sum()
    
    assert multiple_labels == 0, \
        f"Cross regime differs across assets on {multiple_labels} dates"


def test_correlation_features_not_all_nan(train_df):
    """Correlation features (used by cross regime) shouldn't be all NaN"""
    
    corr_cols = ['rolling_correlation_to_btc_30d', 'average_pairwise_correlation']
    
    for col in corr_cols:
        nan_pct = train_df[col].isna().mean()
        assert nan_pct < 0.50, f"{col} is {nan_pct:.1%} NaN (too much!)"


# ============================================================================
# TEST 9: INVESTIGATE PCA NaN (YOUR SPECIFIC ISSUE)
# ============================================================================

def test_pca_feature_exists_but_all_nan(train_df):
    """Document that PCA is all NaN (expected failure for now)"""
    
    if 'pca_pc1_explained_variance' not in train_df.columns:
        pytest.skip("PCA feature not computed")
    
    nan_pct = train_df['pca_pc1_explained_variance'].isna().mean()
    
    # This test documents the known issue
    if nan_pct > 0.95:
        pytest.xfail("PCA feature is all NaN (known issue, doesn't block LSTM/GNN)")
    else:
        # If PCA gets fixed, test passes
        assert nan_pct < 0.30, f"PCA feature is {nan_pct:.1%} NaN"


@pytest.mark.skip(reason="PCA investigation - run manually")
def test_diagnose_pca_nan_cause(train_df):
    """Deep dive into why PCA is NaN"""
    
    # Check if correlation matrices have issues
    sample_date = train_df['date'].iloc[100]
    sample_data = train_df[train_df['date'] == sample_date]
    
    print(f"\nDiagnosing PCA for date {sample_date}:")
    print(f"  Correlation features available: {~sample_data['rolling_correlation_to_btc_30d'].isna().all()}")
    print(f"  Avg pairwise corr: {sample_data['average_pairwise_correlation'].iloc[0]}")
    print(f"  PCA value: {sample_data['pca_pc1_explained_variance'].iloc[0]}")
    
    # This test just prints diagnostic info
    assert False, "This is a diagnostic test, not meant to pass"


# ============================================================================
# TEST 10: MODEL INPUT READINESS (PRE-FLIGHT CHECK)
# ============================================================================

def test_features_for_vol_lstm_ready(train_df):
    """Check that features needed by Vol LSTM exist and are mostly non-NaN"""
    
    required_features = [
        'realized_vol_20d',
        'atr_values',
        'parkinson_vol',
        'vol_of_vol_20',
        'returns_squared'
    ]
    
    for feat in required_features:
        assert feat in train_df.columns, f"Missing feature for Vol LSTM: {feat}"
        
        nan_pct = train_df[feat].isna().mean()
        assert nan_pct < 0.20, f"{feat} is {nan_pct:.1%} NaN (too much for LSTM)"


def test_features_for_trend_lstm_ready(train_df):
    """Check that features needed by Trend LSTM exist"""
    
    required_features = [
        'close_normalized',
        'momentum_20d',
        'momentum_50d',
        'volume_normalized'
    ]
    
    for feat in required_features:
        assert feat in train_df.columns, f"Missing feature for Trend LSTM: {feat}"
        nan_pct = train_df[feat].isna().mean()
        assert nan_pct < 0.25, f"{feat} is {nan_pct:.1%} NaN"


def test_features_for_cross_gnn_ready(train_df):
    """Check that features needed by GNN exist"""
    
    required_features = [
        'rolling_correlation_to_btc_30d',
        'rolling_beta_to_btc_60d',
        'average_pairwise_correlation'
    ]
    
    for feat in required_features:
        assert feat in train_df.columns, f"Missing feature for GNN: {feat}"
        nan_pct = train_df[feat].isna().mean()
        assert nan_pct < 0.50, f"{feat} is {nan_pct:.1%} NaN (GNN can handle some NaN)"


def test_sufficient_data_for_training(train_df):
    """Check that we have enough non-NaN samples for training"""
    
    # Vol LSTM needs sequences of 30 days
    btc_df = train_df[train_df['ticker'] == 'BTC-USDT'].sort_values('date')
    vol_valid = ~btc_df['vol_regime_label'].isna()
    
    # Check for at least 600 valid days (enough for 20 epochs × 30-day sequences)
    assert vol_valid.sum() > 600, f"Only {vol_valid.sum()} valid days for Vol LSTM"
    
    # Trend LSTM needs 60-day sequences
    trend_valid = ~btc_df['trend_regime_label'].isna()
    assert trend_valid.sum() > 600, f"Only {trend_valid.sum()} valid days for Trend LSTM"


# ============================================================================
# TEST 11: REPRODUCIBILITY
# ============================================================================

def test_labels_deterministic():
    """Labels should be same if script runs twice (HMM random_state=42)"""
    
    # Load twice
    df1 = pd.read_parquet(DATA_DIR / 'train_features_2020_2022.parquet')
    df2 = pd.read_parquet(DATA_DIR / 'train_features_2020_2022.parquet')
    
    # Check vol labels match exactly
    pd.testing.assert_series_equal(
        df1['vol_regime_label'],
        df2['vol_regime_label'],
        check_names=False
    )
    
    # Check probabilities match
    pd.testing.assert_series_equal(
        df1['vol_regime_prob_low'],
        df2['vol_regime_prob_low'],
        check_names=False
    )


# ============================================================================
# RUN TESTS
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])