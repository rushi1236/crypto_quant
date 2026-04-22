#!/usr/bin/env python3

"""
feature engineering Script
==============================

Purpose:
    Transforms daily aggregates to regime-specific features in four splits for all crypto assets.
    
Input:
    - data/aggregate/ {asset}-USDT_daily.parquet (daily bars)
    
Output:
    - data/features:
        training_set: "data/features/train_features_2020_2022.parquet"
        validation_set: "data/features/val_features_2023.parquet"
        test_set: "data/features/test_features_2024.parquet"
        holdout_set: "data/features/holdout_features_2025.parquet"
    - data/features/features_report.md (validation summary)

Usage:
    python scripts/01_engineer_features.py
    
Configuration:
    Reads from schema/features.yaml for feature list and splits.

Author: Rushi
Phase: 2 - Week 1
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path
from datetime import datetime, date, timedelta
import logging
#from sklearn.decomposition import PCA
from scipy import stats

# ============================================================================
# LOGGING SETUP
# ============================================================================

logs_dir = Path(__file__).parent.parent / 'logs'
logs_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format = '[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(logs_dir/ 'features.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

base_dir = Path(__file__).resolve().parent.parent

data_dir = base_dir / "data"
aggregates_dir = data_dir / "aggregates"
feature_dir = data_dir / "features"
feature_dir.mkdir(parents=True, exist_ok=True)

# ============================================================================
# LOADING AGGREGATES
# ============================================================================

# STEP 1: VERIFY AGGREGATE FILES
parquet_files = sorted(aggregates_dir.glob("*.parquet"))
logger. info("Found %d aggregates parquet files", len(parquet_files))
for p in parquet_files:
    logger.info("Aggregates file: %s", p.name)

# STEP 2: EXTRACT ASSET UNIVERSE
tickers = [p.stem.replace("_daily", "") for p in parquet_files]
logger.info("Asset Universe (%d): %s", len(tickers), tickers)

# STEP 3: ASSERT EXPECTATIONS
expected_assets = 13
assert len(tickers) == expected_assets, (
    f"Expected {expected_assets} Assets Found {len(tickers)}"
)

# STEP 4: LOAD AGGREGATES
assets_df = {}
for path in parquet_files:
    ticker = path.stem.replace("_daily", "")
    df = pd.read_parquet(path)

    logger.info(
    "Loaded %s: %d rows, columns=%s",
    ticker,
    len(df),
    list(df.columns),

    )

    assets_df[ticker] = df

# ============================================================================
# FEATURE UNIVERSE(SINGLE ASSETS)
# ============================================================================

#VOLATALITY_CORE
def volatility_core(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volatility-related features for Vol LSTM.

    Primary consumer:
    - Vol LSTM (volatility regime detection)

    Secondary consumer:
    - Trend LSTM (regime transition context)

    Features included:
    - realized_vol_5d
    - realized_vol_10d
    - realized_vol_20d
    - realized_vol_60d
    - parkinson_vol
    - garman_klass_vol
    - vol_of_vol: rolling std of realized_vol_20d
    - volume_volatility: rolling std of daily volume
    - returns_squared: daily log return squared

    Rationale:
    These features measure dispersion, instability, and clustering
    of price and volume movements, which define volatility regimes.

    Notes:
    - Uses only historical information (no look-ahead)
    - Cross-asset volatility handled separately
    """

    #log_returns
    log_ret = np.log(df['close'] / df['close'].shift(1))

    #relialized vol in 4 windows - Calculate realized volatility (rolling standard deviation of log returns)
    df['realized_vol_5d'] = log_ret.rolling(5).std() * np.sqrt(365)
    df["realized_vol_10d"] = log_ret.rolling(10).std() * np.sqrt(365)
    df['realized_vol_20d'] = log_ret.rolling(20).std() * np.sqrt(365)
    df['realized_vol_60d'] = log_ret.rolling(60).std() * np.sqrt(365)

    # Average True Range (ATR) - Measures volatility using the full range of price movement (high-low-close)
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift(1)).abs()
    low_close = (df['low'] - df['close'].shift(1)).abs()
    True_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr_values'] = True_range.rolling(14).mean()

    #Parkinson Volatility - Volatility estimator using only high and low prices.
    hl_ratio = np.log(df['high'] / df['low']) ** 2
    df['parkinson_vol'] = np.sqrt((1/(4*np.log(2)))) * hl_ratio.rolling(20).mean() * np.sqrt(365)

    # Garman-Klass Volatility - More efficient volatility estimator using open, high, low, close.
    hl_ratio = 0.5 * (np.log(df['high'] / df['low']) **2)
    co_term = (2*np.log(2) - 1) * (np.log(df['close'] / df['open']) **2)
    gk_squared = hl_ratio - co_term 
    df['garman_klass_vol'] = np.sqrt(gk_squared.rolling(20).mean()) * np.sqrt(365)

    #Volatility of Volatility (Vol-of-Vol) - Standard deviation of realized volatility itself.
    df['vol_of_vol_5'] = df['realized_vol_5d'].rolling(5).std()
    df['vol_of_vol_10'] = df['realized_vol_10d'].rolling(10).std()
    df['vol_of_vol_20'] = df['realized_vol_20d'].rolling(20).std()
    df['vol_of_vol_60'] = df['realized_vol_60d'].rolling(60).std()

    # Volume Volatility - Standard deviation of trading volume.
    df['volume_volatility_5'] = df['volume'].rolling(5).std()
    df['volume_volatility_10'] = df['volume'].rolling(10).std()
    df['volume_volatility_20'] = df['volume'].rolling(20).std()
    df['volume_volatility_60'] = df['volume'].rolling(60).std()

    #Returns Squared - Squared log returns (GARCH model input).
    df['returns_squared'] = log_ret ** 2

    # vol lag features
    df['realized_vol_20d_lag1'] = df['realized_vol_20d'].shift(1)
    df['realized_vol_20d_lag5'] = df['realized_vol_20d'].shift(5)

    return df

#PRICE MOEMNTUM CORE
def price_momentum_core(df: pd.DataFrame) -> pd.DataFrame:
    """
    Price and momentum features for Trend LSTM.

    Primary consumer:
    - Trend LSTM (directional regime detection)

    Features included:
    - log_return: Daily close-to-close log return
    - momentum_20d: 20-day price momentum
    - momentum_50d: 50-day price momentum
    - close_normalized: 200-day z-score of close price
    - linear_regression_slope: 20-day slope of log-price
    - rate_of_change_10d: 10-day price rate of change

    Rationale:
    These features capture direction, strength, and persistence
    of price trends at multiple horizons.

    Notes:
    - All features are single-asset
    - No cross-asset information is used
    """
    
     #log_returns
    log_ret = np.log(df['close'] / df['close'].shift(1))

    # Momentum (20d and 50d) 
    df['momentum_20d'] = (df['close'] - df['close'].shift(20)) / df['close'].shift(20)
    df['momentum_50d'] = (df['close'] - df['close'].shift(50)) / df['close'].shift(50)

    # Close Normalized (Z-Score) - How many standard deviations is price from its mean?
    rolling_mean = df['close'].rolling(200).mean()
    rolling_std = df['close'].rolling(200).std()
    df['close_normalized'] = (df['close'] - rolling_mean) / rolling_std

    #  Linear Regression Slope -  Best-fit trend line slope.
    x = np.arange(20)
    x_mean = x.mean()
    denom = np.sum((x - x_mean) ** 2)
    df["linear_regression_slope"] = (log_ret.rolling(20).apply(lambda y: np.sum((x - x_mean) * (y - y.mean())) / denom, raw=True))

    # Rate of Change (10d) - Short-term momentum (faster than 20d).
    df['rate_of_change'] = df['close'] - df['close'].shift(10) / df['close'].shift(10)

    # price lag features
    df['momentum_20d_lag1'] = df['momentum_20d'].shift(1)

    return df

# VOLUME CORE
def volume_core(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volume-based features.

    Primary consumer:
    - Trend LSTM (trend confirmation and participation strength)

    Secondary consumer:
    - Vol LSTM (early warning for volatility expansion)

    Not used by:
    - Cross-Asset GNN
"""

# Volume Normalized - Current volume relative to 30-day average.
    df['volume_normalized'] = df['volume'] / df['volume'].rolling(30).mean()

# Volume Change - Day-over-day volume acceleration.
    df['volume_change'] = ( df['volume'] - df['volume'].shift(1)) / df['volume'].shift(1)

    return df

#CANDIDATE CORE
def candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Candidate (non-core) single-asset features.

    Status:
    - Experimental
    - Subject to feature selection (correlation, MI, ablation)

    Purpose:
    These features capture higher-order distributional properties,
    trend strength proxies, and regime persistence effects that may
    improve regime classification but are not guaranteed to generalize.

    Feature groups included:
    1. Statistical moments
       - returns_skewness_30d
       - returns_kurtosis_30d

    2. Technical indicators (mathematically justified only)
       - adx_14d (trend strength, not direction)
       - bollinger_band_width (standardized volatility proxy)


    Primary consumers:
    - Vol LSTM (tail risk, volatility clustering)
    - Trend LSTM (trend strength confirmation)

    Not guaranteed for inclusion:
    - These features are evaluated after core features
    - Retained only if they add predictive power beyond the core set

    Notes:
    - No feature in this group is required for model correctness
    - Dropping any candidate feature must not break the pipeline
    - All features must obey no-lookahead constraints
    """

    log_ret = np.log(df['close'] / df['close'].shift(1))

    # returns_skewness_30d - Asymmetry in return distribution.
    df['return_skewness_30d'] = log_ret.rolling(30).skew()

    # Returns Kurtosis (30d) - "Tailedness" of return distribution
    df['return_kurtosis_30d'] = log_ret.rolling(30).kurt()

    # Bollinger Band Width - Volatility proxy using standard deviation bands
    rolling_mean = df['close'].rolling(20).mean()
    rolling_std = df['close'].rolling(20).std()
    num_std = 2.0
    upper_band = rolling_mean + (rolling_std + num_std)
    lower_band = rolling_mean - (rolling_std + num_std)

    df['bb_width'] = (upper_band - lower_band) / rolling_mean

    return df

def calculate_single_asset_features(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Calculate all single-asset features"""
    
    df = df.copy()  # Don't modify original
    df['ticker'] = ticker  # Add ticker column
    
    # Calculate features (call all functions)
    df = volatility_core(df)
    df = price_momentum_core(df)
    df = volume_core(df)
    df = candidate_features(df)
    
    return df


def cross_asset_core(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cross-asset features for Cross-Sectional Regime model.

    Primary consumer:
    - Cross-Sectional Regime model (market convergence/divergence)

    Features included:
    - rolling_correlation_to_btc_30d
    - rolling_beta_to_btc_60d
    - correlation_change_7d
    - pca_pc1_explained_variance
    - average_pairwise_correlation

    Rationale:
    These features capture co-movement structure across assets,
    BTC systematic loading, and market-wide factor dominance.

    Notes:
    - Uses only historical values (no look-ahead)
    - Market-level features are computed per date and broadcast to each asset
    """

    required_cols = {"date", "ticker", "close"}
    missing_cols = required_cols - set(df.columns)
    assert not missing_cols, f"Missing columns for cross_asset_core: {sorted(missing_cols)}"

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["date", "ticker"]).reset_index(drop=True)

    close_wide = out.pivot(index="date", columns="ticker", values="close").sort_index()
    returns_wide = np.log(close_wide / close_wide.shift(1))

    btc_candidates = [c for c in returns_wide.columns if c.upper().startswith("BTC")]
    assert btc_candidates, "BTC ticker not found for cross-asset calculations"
    btc_ticker = "BTC-USDT" if "BTC-USDT" in returns_wide.columns else btc_candidates[0]
    btc_ret = returns_wide[btc_ticker]

    rolling_corr_30 = returns_wide.rolling(30, min_periods=30).corr(btc_ret)
    rolling_cov_60 = returns_wide.rolling(60, min_periods=60).cov(btc_ret)
    btc_var_60 = btc_ret.rolling(60, min_periods=60).var()
    rolling_beta_60 = rolling_cov_60.div(btc_var_60, axis=0)
    corr_change_7d = rolling_corr_30 - rolling_corr_30.shift(7)

    # 30-day rolling correlation matrices (date x asset x asset)
    rolling_corr_cube = returns_wide.rolling(30, min_periods=30).corr()
    n_dates = len(returns_wide.index)
    n_assets = len(returns_wide.columns)
    corr_cube = rolling_corr_cube.to_numpy(dtype=np.float64).reshape(n_dates, n_assets, n_assets)

    # Average pairwise correlation per date (upper triangle mean)
    upper_i, upper_j = np.triu_indices(n_assets, k=1)
    pair_vals = corr_cube[:, upper_i, upper_j]
    avg_pair_vals = np.full(n_dates, np.nan, dtype=np.float64)
    valid_pair = ~np.isnan(pair_vals).all(axis=1)
    if valid_pair.any():
        avg_pair_vals[valid_pair] = np.nanmean(pair_vals[valid_pair], axis=1)
    avg_pairwise = pd.Series(avg_pair_vals, index=returns_wide.index, name="average_pairwise_correlation")

    # PC1 explained variance from correlation matrix eigen-spectrum
    pc1_vals = np.full(n_dates, np.nan, dtype=np.float64)
    valid_mats = ~np.isnan(corr_cube).any(axis=(1, 2))
    if valid_mats.any():
        eigvals = np.linalg.eigvalsh(corr_cube[valid_mats])
        eigsum = eigvals.sum(axis=1)
        pc1_vals[valid_mats] = np.where(eigsum > 0, eigvals[:, -1] / eigsum, np.nan)
    pc1_explained = pd.Series(pc1_vals, index=returns_wide.index, name="pca_pc1_explained_variance")

    asset_level = pd.concat(
        [
            rolling_corr_30.stack(dropna=False).rename("rolling_correlation_to_btc_30d"),
            rolling_beta_60.stack(dropna=False).rename("rolling_beta_to_btc_60d"),
            corr_change_7d.stack(dropna=False).rename("correlation_change_7d"),
        ],
        axis=1,
    ).reset_index()

    market_level = pd.concat([pc1_explained, avg_pairwise], axis=1).reset_index()

    out = out.merge(asset_level, on=["date", "ticker"], how="left", sort=False)
    out = out.merge(market_level, on="date", how="left", sort=False)
    return out


def time_based_splits(df: pd.DataFrame):
    """
    Create time-based train/validation/test/holdout splits.

    Split windows:
    - train:   2020-01-01 to 2022-12-31
    - val:     2023-01-01 to 2023-12-31
    - test:    2024-01-01 to 2024-12-31
    - holdout: 2025-01-01 to 2025-12-31

    Notes:
    - Date windows match schema/features.yaml file_output section
    - All boundaries are inclusive
    """

    assert "date" in df.columns, "Missing required 'date' column for split"

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    train = out[(out["date"] >= "2020-01-01") & (out["date"] <= "2022-12-31")].copy()
    val = out[(out["date"] >= "2023-01-01") & (out["date"] <= "2023-12-31")].copy()
    test = out[(out["date"] >= "2024-01-01") & (out["date"] <= "2024-12-31")].copy()
    holdout = out[(out["date"] >= "2025-01-01") & (out["date"] <= "2025-12-31")].copy()

    assert len(train) > 0, "Train split empty (2020-2022)"
    assert len(val) > 0, "Validation split empty (2023)"
    assert len(test) > 0, "Test split empty (2024)"
    assert len(holdout) > 0, "Holdout split empty (2025)"

    return train, val, test, holdout


def generate_features_report(
    asset_results: list[dict],
    output_dir: Path,
    combined_shape: tuple[int, int],
    split_stats: dict[str, int],
) -> None:
    """Generate markdown summary report for feature engineering outputs."""
    report = []
    report.append("# Feature Engineering Report\n")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

    successful_assets = [r for r in asset_results if r["status"] == "success"]
    failed_assets = [r for r in asset_results if r["status"] == "failed"]

    report.append("## Summary\n")
    report.append(f"- Total assets processed: {len(asset_results)}\n")
    report.append(f"- Assets processed successfully: {len(successful_assets)}\n")
    report.append(f"- Assets failed: {len(failed_assets)}\n")
    report.append(f"- Total rows (combined): {combined_shape[0]}\n")
    report.append(f"- Total columns (combined): {combined_shape[1]}\n")
    report.append(f"- Train rows (2020-2022): {split_stats['train']}\n")
    report.append(f"- Validation rows (2023): {split_stats['val']}\n")
    report.append(f"- Test rows (2024): {split_stats['test']}\n")
    report.append(f"- Holdout rows (2025): {split_stats['holdout']}\n\n")

    report.append("## Asset Details\n\n")
    for result in asset_results:
        report.append(f"### {result['asset']}\n")
        if result["status"] == "success":
            report.append(f"- Rows: {result['rows']}\n")
            report.append(f"- Features added: {result['features_added']}\n")
            report.append(f"- NaN percentage: {result['nan_pct']:.2f}%\n")
            report.append("- Status: ✅ Feature engineering completed\n\n")
        else:
            report.append("- Status: ❌ Failed\n")
            report.append(f"- Error: {result['error']}\n\n")

    report_path = output_dir / "features_report.md"
    report_path.write_text("".join(report))
    logger.info(f"Report saved to: {report_path}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main feature engineering pipeline"""
    
    logger.info("="*80)
    logger.info("CRYPTO REGIME-AWARE TRADING - FEATURE ENGINEERING")
    logger.info("="*80)
    
    # Assets already loaded at top of script in assets_df dictionary
    
    # ========================================================================
    # STEP 5: CALCULATE SINGLE-ASSET FEATURES FOR ALL ASSETS
    # ========================================================================
    
    logger.info("")
    logger.info("="*80)
    logger.info("STEP 5: CALCULATING SINGLE-ASSET FEATURES")
    logger.info("="*80)
    
    all_features = []
    failed_assets = []
    asset_results = []
    
    for i, (ticker, df) in enumerate(assets_df.items(), 1):
        logger.info(f"[{i}/{len(assets_df)}] Processing {ticker}...")
        
        try:
            # ASSERTION 1: Input validation
            assert len(df) > 0, f"{ticker}: Empty DataFrame"
            assert 'date' in df.columns, f"{ticker}: Missing 'date' column"
            assert 'close' in df.columns, f"{ticker}: Missing 'close' column"
            
            # Calculate features
            df_with_features = calculate_single_asset_features(df, ticker)
            
            # ASSERTION 2: Features were added
            original_cols = len(df.columns)
            new_cols = len(df_with_features.columns)
            assert new_cols > original_cols, f"{ticker}: No features added! ({original_cols} -> {new_cols})"
            
            # ASSERTION 3: No complete NaN columns
            nan_cols = df_with_features.columns[df_with_features.isna().all()].tolist()
            assert len(nan_cols) == 0, f"{ticker}: Columns with all NaN: {nan_cols}"
            
            # ASSERTION 4: Ticker column exists and correct
            assert 'ticker' in df_with_features.columns, f"{ticker}: Missing 'ticker' column"
            assert df_with_features['ticker'].iloc[0] == ticker, f"{ticker}: Ticker mismatch"
            
            # Log success
            features_added = new_cols - original_cols
            nan_pct = (df_with_features.isna().sum().sum() / (len(df_with_features) * new_cols)) * 100
            
            logger.info(f"  ✅ {ticker}: {len(df_with_features)} rows, {features_added} features added")
            logger.info(f"     NaN percentage: {nan_pct:.2f}% (expected due to rolling windows)")
            
            # Add to list
            all_features.append(df_with_features)
            asset_results.append(
                {
                    "asset": ticker,
                    "status": "success",
                    "rows": len(df_with_features),
                    "features_added": features_added,
                    "nan_pct": nan_pct,
                }
            )
            
        except AssertionError as e:
            logger.error(f"  ❌ {ticker} FAILED validation: {e}")
            failed_assets.append(ticker)
            asset_results.append(
                {
                    "asset": ticker,
                    "status": "failed",
                    "error": str(e),
                }
            )
            
        except Exception as e:
            logger.error(f"  ❌ {ticker} FAILED with error: {e}")
            failed_assets.append(ticker)
            asset_results.append(
                {
                    "asset": ticker,
                    "status": "failed",
                    "error": str(e),
                }
            )
    
    # ASSERTION 5: At least some assets succeeded
    assert len(all_features) > 0, "No assets processed successfully!"
    
    # ASSERTION 6: All or most assets succeeded
    success_rate = len(all_features) / len(assets_df)
    assert success_rate >= 0.8, f"Only {success_rate*100:.0f}% assets succeeded (threshold: 80%)"
    
    # Summary
    logger.info("")
    logger.info("="*80)
    logger.info("FEATURE CALCULATION SUMMARY")
    logger.info("="*80)
    logger.info(f"Total assets attempted: {len(assets_df)}")
    logger.info(f"Successfully processed:  {len(all_features)}")
    logger.info(f"Failed:                  {len(failed_assets)}")
    
    if failed_assets:
        logger.warning(f"Failed assets: {failed_assets}")
    else:
        logger.info("✅ ALL ASSETS PROCESSED SUCCESSFULLY")
    
    # Calculate total rows
    total_rows = sum(len(df) for df in all_features)
    logger.info(f"Total rows across all assets: {total_rows:,}")
    logger.info("="*80)
    
    # ========================================================================
    # STEP 6: STACK TO LONG FORMAT
    # ========================================================================
    
    logger.info("")
    logger.info("="*80)
    logger.info("STEP 6: STACKING TO LONG FORMAT")
    logger.info("="*80)
    
    if len(all_features) == 1:
        combined = all_features[0].reset_index(drop=True)
    else:
        combined = pd.concat(all_features, ignore_index=True, copy=False)

    logger.info(f"Stacked shape: {combined.shape[0]:,} rows x {combined.shape[1]} columns")
    
    # ========================================================================
    # STEP 7: CROSS-ASSET FEATURES
    # ========================================================================
    
    logger.info("")
    logger.info("="*80)
    logger.info("STEP 7: CROSS-ASSET FEATURES")
    logger.info("="*80)

    combined = cross_asset_core(combined)
    logger.info(
        "Cross-asset features added: rolling_correlation_to_btc_30d, "
        "rolling_beta_to_btc_60d, correlation_change_7d, "
        "pca_pc1_explained_variance, average_pairwise_correlation"
    )
    
    # ========================================================================
    # STEP 8: TIME-BASED SPLITS
    # ========================================================================
    
    logger.info("")
    logger.info("="*80)
    logger.info("STEP 8: TIME-BASED SPLITS")
    logger.info("="*80)

    train_df, val_df, test_df, holdout_df = time_based_splits(combined)
    logger.info(f"Train split (2020-2022): {len(train_df):,} rows")
    logger.info(f"Validation split (2023): {len(val_df):,} rows")
    logger.info(f"Test split (2024): {len(test_df):,} rows")
    logger.info(f"Holdout split (2025): {len(holdout_df):,} rows")
    
    # ========================================================================
    # STEP 9: SAVE OUTPUTS
    # ========================================================================
    
    logger.info("")
    logger.info("="*80)
    logger.info("STEP 9: SAVE OUTPUTS")
    logger.info("="*80)

    train_path = feature_dir / "train_features_2020_2022.parquet"
    val_path = feature_dir / "val_features_2023.parquet"
    test_path = feature_dir / "test_features_2024.parquet"
    holdout_path = feature_dir / "holdout_features_2025.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)
    holdout_df.to_parquet(holdout_path, index=False)

    logger.info(f"Saved: {train_path}")
    logger.info(f"Saved: {val_path}")
    logger.info(f"Saved: {test_path}")
    logger.info(f"Saved: {holdout_path}")

    split_stats = {
        "train": len(train_df),
        "val": len(val_df),
        "test": len(test_df),
        "holdout": len(holdout_df),
    }
    generate_features_report(
        asset_results=asset_results,
        output_dir=feature_dir,
        combined_shape=combined.shape,
        split_stats=split_stats,
    )
    
    logger.info("")
    logger.info("="*80)
    logger.info("FEATURE ENGINEERING COMPLETE")
    logger.info("="*80)


if __name__ == "__main__":
    main()
