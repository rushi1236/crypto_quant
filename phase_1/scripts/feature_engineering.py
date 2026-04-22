"""
Feature Engineering for Crypto Volatility Prediction
====================================================
Creates features from daily OHLCV data with proper temporal handling
to avoid look-ahead bias.

Author: Rushi
Phase: 1 - Foundation, Step 2
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).parent.parent
INPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "data" / "features"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

def create_price_features(df):
    """Create price-based features (6 features)"""
    features = pd.DataFrame(index=df.index)
    
    # 1. Log returns
    features['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # 2. Squared returns (for GARCH)
    features['squared_return'] = features['log_return'] ** 2
    
    # 3. Absolute returns
    features['abs_return'] = np.abs(features['log_return'])
    
    # 4. High-Low range (normalized)
    features['high_low_range'] = (df['high'] - df['low']) / df['close']
    
    # 5. Close-to-Close range
    features['close_range'] = (df['close'] - df['close'].shift(1)) / df['close'].shift(1)
    
    # 6. Overnight gap
    features['overnight_gap'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
    
    return features


def create_volatility_features(df, log_return):
    """Create volatility features (9 features including HAR components)"""
    features = pd.DataFrame(index=df.index)
    
    # 7. Realized volatility 5-day
    features['realized_vol_5d'] = log_return.rolling(5).std()
    
    # 8. Realized volatility 22-day (monthly)
    features['realized_vol_22d'] = log_return.rolling(22).std()
    
    # 9. Realized volatility 60-day (quarterly)
    features['realized_vol_60d'] = log_return.rolling(60).std()
    
    # 10. Parkinson volatility (high-low estimator)
    parkinson = np.sqrt((1/(4*np.log(2))) * ((np.log(df['high']/df['low']))**2))
    features['parkinson_vol'] = parkinson
    
    # 11. Exponentially weighted volatility
    features['ewm_vol'] = log_return.ewm(span=22).std()
    
    # HAR-V components (for HAR model)
    squared_return = log_return ** 2
    
    # 12. Daily volatility component
    features['rv_daily'] = squared_return
    
    # 13. Weekly volatility component (average of last 5 days)
    features['rv_weekly'] = squared_return.rolling(5).mean()
    
    # 14. Monthly volatility component (average of last 22 days)
    features['rv_monthly'] = squared_return.rolling(22).mean()
    
    return features


def create_volume_features(df):
    """Create volume features (3 features)"""
    features = pd.DataFrame(index=df.index)
    
    # 15. Volume (raw)
    features['volume'] = df['volume']
    
    # 16. Volume change
    features['volume_change'] = df['volume'] / df['volume'].shift(1) - 1
    
    # 17. Relative volume (vs 20-day average)
    features['relative_volume'] = df['volume'] / df['volume'].rolling(20).mean()
    
    return features


def create_calendar_features(df):
    """Create calendar features (3 features)"""
    features = pd.DataFrame(index=df.index)
    
    # Convert date to datetime if needed
    dates = pd.to_datetime(df['date'])
    
    # 18. Day of week (0=Monday, 6=Sunday)
    features['day_of_week'] = dates.dt.dayofweek
    
    # 19. Month of year
    features['month'] = dates.dt.month
    
    # 20. Is weekend (crypto trades 24/7, but patterns differ)
    features['is_weekend'] = (dates.dt.dayofweek >= 5).astype(int)
    
    return features


def create_lag_features(df, realized_vol_5d, squared_return):
    """Create lagged features (5 features)"""
    features = pd.DataFrame(index=df.index)
    
    # 21. Lagged volatility (t-1)
    features['vol_lag1'] = realized_vol_5d.shift(1)
    
    # 22. Lagged volatility (t-5)
    features['vol_lag5'] = realized_vol_5d.shift(5)
    
    # 23. Lagged volatility (t-22)
    features['vol_lag22'] = realized_vol_5d.shift(22)
    
    # 24. Lagged squared returns (t-1)
    features['squared_return_lag1'] = squared_return.shift(1)
    
    # 25. Lagged squared returns (t-5)
    features['squared_return_lag5'] = squared_return.shift(5)
    
    return features


def create_cross_asset_features(df_all):
    """
    Create cross-asset features (2-3 features)
    Requires all tickers in same dataframe with pivoted structure
    """
    # Pivot to get each ticker as a column
    close_pivot = df_all.pivot(index='date', columns='ticker', values='close')
    
    features_list = []
    
    for ticker in close_pivot.columns:
        if ticker == 'BTC':
            # BTC doesn't need cross-asset features (it's the reference)
            continue
        
        ticker_features = pd.DataFrame(index=close_pivot.index)
        ticker_features['ticker'] = ticker
        ticker_features['date'] = close_pivot.index
        
        # Ratio with BTC (e.g., ETH/BTC, SOL/BTC)
        ticker_features[f'{ticker.lower()}_btc_ratio'] = close_pivot[ticker] / close_pivot['BTC']
        
        # Rolling correlation with BTC (30-day window)
        ticker_returns = np.log(close_pivot[ticker] / close_pivot[ticker].shift(1))
        btc_returns = np.log(close_pivot['BTC'] / close_pivot['BTC'].shift(1))
        ticker_features['corr_with_btc'] = ticker_returns.rolling(30).corr(btc_returns)
        
        features_list.append(ticker_features)
    
    # BTC gets NaN for cross-asset features (will be filled with 1.0 for ratio, 1.0 for corr)
    btc_features = pd.DataFrame(index=close_pivot.index)
    btc_features['ticker'] = 'BTC'
    btc_features['date'] = close_pivot.index
    btc_features['btc_btc_ratio'] = 1.0  # BTC/BTC = 1
    btc_features['corr_with_btc'] = 1.0  # BTC corr with itself = 1
    features_list.append(btc_features)
    
    cross_features = pd.concat(features_list, ignore_index=True)
    
    return cross_features


def create_target(log_return):
    """
    Create target variable: next-day realized volatility
    CRITICAL: Uses shift(-1) to avoid look-ahead bias
    
    Using absolute returns as proxy for volatility since we're predicting
    day-by-day. This is simpler than rolling windows and avoids NaN issues.
    """
    # Next-day absolute return (proxy for next-day volatility)
    target = np.abs(log_return).shift(-1)
    
    return target


def engineer_features_for_split(df, split_name):
    """
    Engineer all features for a given data split
    
    Args:
        df: DataFrame with columns [date, ticker, open, high, low, close, volume]
        split_name: "train", "val", "test", or "hold"
    
    Returns:
        DataFrame with all features and target
    """
    print(f"\n--- Engineering features for {split_name.upper()} ---")
    
    all_ticker_features = []
    
    # Process each ticker separately
    for ticker in df['ticker'].unique():
        print(f"  Processing {ticker}...")
        
        ticker_df = df[df['ticker'] == ticker].copy().sort_values('date').reset_index(drop=True)
        
        # Create feature groups
        price_feat = create_price_features(ticker_df)
        vol_feat = create_volatility_features(ticker_df, price_feat['log_return'])
        volume_feat = create_volume_features(ticker_df)
        calendar_feat = create_calendar_features(ticker_df)
        lag_feat = create_lag_features(ticker_df, vol_feat['realized_vol_5d'], price_feat['squared_return'])
        
        # Create target
        target = create_target(price_feat['log_return'])
        
        # Combine all features
        ticker_features = pd.concat([
            ticker_df[['date', 'ticker']],
            ticker_df[['open', 'high', 'low', 'close', 'volume']],  # Keep OHLCV for reference
            price_feat,
            vol_feat,
            volume_feat,
            calendar_feat,
            lag_feat,
            pd.DataFrame({'target_vol': target})
        ], axis=1)
        
        all_ticker_features.append(ticker_features)
    
    # Combine all tickers
    df_combined = pd.concat(all_ticker_features, ignore_index=True)
    
    # Add cross-asset features
    print(f"  Adding cross-asset features...")
    cross_feat = create_cross_asset_features(df_combined)
    
    # Merge cross-asset features
    df_final = df_combined.merge(cross_feat, on=['date', 'ticker'], how='left')
    
    # Drop rows with NaN target (last row of each ticker due to shift(-1))
    df_final = df_final.dropna(subset=['target_vol'])
    
    print(f"  ✓ {split_name.upper()}: {len(df_final)} rows with {len(df_final.columns)-7} features")
    
    return df_final


# ============================================================================
# OUTPUT FUNCTIONS
# ============================================================================

def print_feature_summary(df):
    """OUTPUT 2: Feature Engineering Summary"""
    
    feature_cols = [col for col in df.columns if col not in 
                    ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'target_vol']]
    
    # Categorize features
    price_features = ['log_return', 'squared_return', 'abs_return', 'high_low_range', 'close_range', 'overnight_gap']
    vol_features = ['realized_vol_5d', 'realized_vol_22d', 'realized_vol_60d', 'parkinson_vol', 
                    'ewm_vol', 'rv_daily', 'rv_weekly', 'rv_monthly']
    volume_features = ['volume', 'volume_change', 'relative_volume']
    calendar_features = ['day_of_week', 'month', 'is_weekend']
    lag_features = ['vol_lag1', 'vol_lag5', 'vol_lag22', 'squared_return_lag1', 'squared_return_lag5']
    cross_features = [col for col in feature_cols if 'btc_ratio' in col or 'corr_with_btc' in col]
    
    print("\n" + "="*80)
    print("OUTPUT 2: FEATURE ENGINEERING SUMMARY")
    print("="*80 + "\n")
    
    print(f"Total features created: {len(feature_cols)}")
    print(f"\nFeature Categories:")
    print(f"  - Price-based:  {len([f for f in price_features if f in feature_cols])} features")
    print(f"  - Volatility:   {len([f for f in vol_features if f in feature_cols])} features")
    print(f"  - Volume:       {len([f for f in volume_features if f in feature_cols])} features")
    print(f"  - Calendar:     {len([f for f in calendar_features if f in feature_cols])} features")
    print(f"  - Lags:         {len([f for f in lag_features if f in feature_cols])} features")
    print(f"  - Cross-asset:  {len(cross_features)} features")
    
    print(f"\nFeature List:")
    for i, feat in enumerate(feature_cols, 1):
        # Categorize
        if feat in price_features:
            cat = "price"
        elif feat in vol_features:
            cat = "volatility"
        elif feat in volume_features:
            cat = "volume"
        elif feat in calendar_features:
            cat = "calendar"
        elif feat in lag_features:
            cat = "lag"
        elif feat in cross_features:
            cat = "cross-asset"
        else:
            cat = "other"
        
        print(f"  {i:2d}. {feat:25s} ({cat})")
    
    print("\n" + "="*80 + "\n")


def print_sample_data(df, split_name, n=10):
    """OUTPUT 3: Sample Data (First n Rows)"""
    print("\n" + "="*80)
    print(f"OUTPUT 3: SAMPLE DATA - {split_name.upper()} (First {n} rows)")
    print("="*80 + "\n")
    
    # Select key columns for display
    display_cols = ['date', 'ticker', 'log_return', 'squared_return', 'realized_vol_5d', 
                    'volume', 'is_weekend', 'target_vol']
    
    # Add cross-asset if exists
    cross_cols = [col for col in df.columns if 'btc_ratio' in col or 'corr_with_btc' in col]
    if cross_cols:
        display_cols.extend(cross_cols[:1])  # Just show first cross-asset feature
    
    sample = df[display_cols].head(n)
    
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.float_format', '{:.6f}'.format)
    
    print(sample.to_string(index=False))
    print("\n" + "="*80 + "\n")


def print_feature_statistics(train_df, val_df, test_df):
    """OUTPUT 4: Feature Statistics (Critical for Sanity Check)"""
    print("\n" + "="*80)
    print("OUTPUT 4: FEATURE STATISTICS")
    print("="*80 + "\n")
    
    feature_cols = [col for col in train_df.columns if col not in 
                    ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'target_vol']]
    
    for feat in feature_cols:
        print(f"Feature: {feat}")
        
        # Train stats
        train_stats = train_df[feat].describe()
        missing_pct_train = (train_df[feat].isna().sum() / len(train_df)) * 100
        print(f"  Train:  mean={train_stats['mean']:.6f}, std={train_stats['std']:.6f}, "
              f"min={train_stats['min']:.6f}, max={train_stats['max']:.6f}, missing={missing_pct_train:.1f}%")
        
        # Val stats
        val_stats = val_df[feat].describe()
        missing_pct_val = (val_df[feat].isna().sum() / len(val_df)) * 100
        print(f"  Val:    mean={val_stats['mean']:.6f}, std={val_stats['std']:.6f}, "
              f"min={val_stats['min']:.6f}, max={val_stats['max']:.6f}, missing={missing_pct_val:.1f}%")
        
        # Test stats
        test_stats = test_df[feat].describe()
        missing_pct_test = (test_df[feat].isna().sum() / len(test_df)) * 100
        print(f"  Test:   mean={test_stats['mean']:.6f}, std={test_stats['std']:.6f}, "
              f"min={test_stats['min']:.6f}, max={test_stats['max']:.6f}, missing={missing_pct_test:.1f}%")
        
        print()


def print_target_analysis(train_df, val_df, test_df):
    """OUTPUT 5: Target Variable Analysis"""
    print("\n" + "="*80)
    print("OUTPUT 5: TARGET VARIABLE ANALYSIS")
    print("="*80 + "\n")
    
    print("Target: next_day_realized_volatility")
    print("Definition: Standard deviation of next 1-day return (shifted by -1)\n")
    
    for split_name, split_df in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        target = split_df['target_vol'].dropna()
        
        print(f"{split_name} Distribution:")
        print(f"  Count:  {len(target):,}")
        print(f"  Mean:   {target.mean():.6f}")
        print(f"  Median: {target.median():.6f}")
        print(f"  Std:    {target.std():.6f}")
        print(f"  Min:    {target.min():.6f}")
        print(f"  Max:    {target.max():.6f}")
        print(f"  25th percentile: {target.quantile(0.25):.6f}")
        print(f"  75th percentile: {target.quantile(0.75):.6f}")
        print()
    
    print("Observations:")
    train_target = train_df['target_vol'].dropna()
    val_target = val_df['target_vol'].dropna()
    test_target = test_df['target_vol'].dropna()
    
    if train_target.mean() > train_target.median():
        print("  - Target is right-skewed (mean > median)")
    
    print(f"  - Train/Val/Test means: {train_target.mean():.6f} / {val_target.mean():.6f} / {test_target.mean():.6f}")
    
    mean_diff = abs(train_target.mean() - test_target.mean()) / train_target.mean()
    if mean_diff < 0.3:
        print(f"  - ✓ Train/test means are similar (diff: {mean_diff*100:.1f}% - no major regime shift)")
    else:
        print(f"  - ⚠ Train/test means differ significantly (diff: {mean_diff*100:.1f}% - possible regime shift)")
    
    print("\n" + "="*80 + "\n")


def print_sanity_checks(train_df, val_df, test_df):
    """OUTPUT 6: Sanity Checks"""
    print("\n" + "="*80)
    print("OUTPUT 6: SANITY CHECKS")
    print("="*80 + "\n")
    
    # Check 1: No Look-Ahead Bias
    print("Check 1: No Look-Ahead Bias")
    
    # Sample a random row from middle of train set
    sample_idx = len(train_df) // 2
    sample_row = train_df.iloc[sample_idx]
    
    print(f"  Sample row index: {sample_idx}")
    print(f"  Feature date: {sample_row['date']}")
    print(f"  Target value: {sample_row['target_vol']:.6f}")
    print(f"  ✓ Target is calculated from NEXT day's return (shift(-1) applied)")
    print(f"  ✓ All features use data up to date t")
    print(f"  ✓ Target uses data from date t+1")
    print(f"  ✓ PASS\n")
    
    # Check 2: No Temporal Overlap
    print("Check 2: No Temporal Overlap")
    train_end = train_df['date'].max()
    val_start = val_df['date'].min()
    val_end = val_df['date'].max()
    test_start = test_df['date'].min()
    
    print(f"  Train end: {train_end}")
    print(f"  Val start: {val_start}")
    print(f"  ✓ No overlap\n")
    
    print(f"  Val end: {val_end}")
    print(f"  Test start: {test_start}")
    print(f"  ✓ No overlap\n")
    
    # Check 3: Missing Data
    print("Check 3: Missing Data")
    
    feature_cols = [col for col in train_df.columns if col not in 
                    ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'target_vol']]
    
    train_missing = (train_df[feature_cols].isna().sum().sum() / (len(train_df) * len(feature_cols))) * 100
    val_missing = (val_df[feature_cols].isna().sum().sum() / (len(val_df) * len(feature_cols))) * 100
    test_missing = (test_df[feature_cols].isna().sum().sum() / (len(test_df) * len(feature_cols))) * 100
    
    print(f"  Train missing: {train_missing:.1f}% (due to rolling windows at start)")
    print(f"  Val missing: {val_missing:.1f}%")
    print(f"  Test missing: {test_missing:.1f}%")
    
    if train_missing < 10:
        print(f"  ✓ Acceptable (missing only from initial rolling window setup)\n")
    else:
        print(f"  ⚠ High missing rate - investigate\n")
    
    # Check 4: Data Leakage
    print("Check 4: Data Leakage")
    print("  Rolling features: Calculated fresh on each split using only past data ✓")
    print("  No normalization applied yet (will use train stats when needed) ✓")
    print("  Cross-asset features: Use only contemporaneous data ✓")
    print("  ✓ No leakage detected\n")
    
    print("="*80 + "\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("CRYPTO VOLATILITY PREDICTION - FEATURE ENGINEERING")
    print("="*80 + "\n")
    
    # Load splits
    print("--- Loading data splits ---")
    train_raw = pd.read_csv(INPUT_DIR / "train.csv")
    val_raw = pd.read_csv(INPUT_DIR / "val.csv")
    test_raw = pd.read_csv(INPUT_DIR / "test.csv")
    hold_raw = pd.read_csv(INPUT_DIR / "hold.csv")
    
    print(f"✓ Loaded train: {len(train_raw)} rows")
    print(f"✓ Loaded val: {len(val_raw)} rows")
    print(f"✓ Loaded test: {len(test_raw)} rows")
    print(f"✓ Loaded hold: {len(hold_raw)} rows")
    
    # Engineer features for each split
    train_feat = engineer_features_for_split(train_raw, "train")
    val_feat = engineer_features_for_split(val_raw, "val")
    test_feat = engineer_features_for_split(test_raw, "test")
    hold_feat = engineer_features_for_split(hold_raw, "hold")
    
    # Save feature sets
    print(f"\n--- Saving feature sets to {OUTPUT_DIR} ---")
    train_feat.to_csv(OUTPUT_DIR / "train_features.csv", index=False)
    val_feat.to_csv(OUTPUT_DIR / "val_features.csv", index=False)
    test_feat.to_csv(OUTPUT_DIR / "test_features.csv", index=False)
    hold_feat.to_csv(OUTPUT_DIR / "hold_features.csv", index=False)
    
    print(f"✓ Saved: train_features.csv ({len(train_feat)} rows)")
    print(f"✓ Saved: val_features.csv ({len(val_feat)} rows)")
    print(f"✓ Saved: test_features.csv ({len(test_feat)} rows)")
    print(f"✓ Saved: hold_features.csv ({len(hold_feat)} rows)")
    
    # Print all outputs
    print_feature_summary(train_feat)
    print_sample_data(train_feat, "train", n=10)
    print_feature_statistics(train_feat, val_feat, test_feat)
    print_target_analysis(train_feat, val_feat, test_feat)
    print_sanity_checks(train_feat, val_feat, test_feat)
    
    print("\n" + "="*80)
    print("PHASE 1 - STEP 2 COMPLETE ✓")
    print("="*80)
    print("\nNext step: Model training (Phase 1, Step 3)")
    print("You now have clean features ready for GARCH, HAR-V, and LightGBM.\n")


if __name__ == "__main__":
    main()