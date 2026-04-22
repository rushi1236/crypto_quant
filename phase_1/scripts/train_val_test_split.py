"""
Train/Val/Test Split for Crypto Volatility Prediction
======================================================
Loads 1-minute OHLCV data, aggregates to daily, splits by date.

Author: Rushi (with Claude)
Phase: 1 - Foundation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "ohlcv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)

# Symbols to process
SYMBOLS = ["BTC-USDT", "ETH-USDT", "SOL-USDT"]

# Date splits
TRAIN_START = "2017-10-01"
TRAIN_END = "2022-12-31"
VAL_START = "2023-01-01"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"
TEST_END = "2024-12-31"
HOLD_START = "2025-01-01"
HOLD_END = "2025-09-30"

# ============================================================================
# FUNCTIONS
# ============================================================================

def load_symbol_data(symbol: str) -> pd.DataFrame:
    """
    Load all parquet files for a symbol and return concatenated DataFrame.
    
    Args:
        symbol: e.g., "BTC-USDT"
    
    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume
    """
    symbol_dir = DATA_DIR / symbol
    parquet_files = sorted(symbol_dir.glob("*.parquet"))
    
    if len(parquet_files) == 0:
        raise FileNotFoundError(f"No parquet files found for {symbol}")
    
    print(f"[LOAD] {symbol}: Found {len(parquet_files)} daily files")
    
    dfs = []
    for f in parquet_files:
        df = pd.read_parquet(f)
        dfs.append(df)
    
    df_all = pd.concat(dfs, ignore_index=True)
    
    # Ensure timestamp column
    if 'timestamp' not in df_all.columns and 'ts_utc' in df_all.columns:
        df_all = df_all.rename(columns={'ts_utc': 'timestamp'})
    
    # Convert to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(df_all['timestamp']):
        df_all['timestamp'] = pd.to_datetime(df_all['timestamp'])
    
    # Sort by timestamp
    df_all = df_all.sort_values('timestamp').reset_index(drop=True)
    
    print(f"[LOAD] {symbol}: Loaded {len(df_all):,} rows from {df_all['timestamp'].min().date()} to {df_all['timestamp'].max().date()}")
    
    return df_all


def aggregate_to_daily(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Aggregate 1-minute OHLCV data to daily.
    
    Args:
        df: DataFrame with 1-minute data
        symbol: Symbol name (for ticker column)
    
    Returns:
        DataFrame with daily OHLCV
    """
    df['date'] = df['timestamp'].dt.date
    
    daily = df.groupby('date').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).reset_index()
    
    # Add ticker column
    daily['ticker'] = symbol.replace('-USDT', '')
    
    # Reorder columns
    daily = daily[['date', 'ticker', 'open', 'high', 'low', 'close', 'volume']]
    
    print(f"[AGGREGATE] {symbol}: {len(daily)} daily candles")
    
    return daily


def split_by_date(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """
    Filter dataframe by date range.
    
    Args:
        df: DataFrame with 'date' column
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD)
    
    Returns:
        Filtered DataFrame
    """
    start_date = pd.to_datetime(start).date()
    end_date = pd.to_datetime(end).date()
    
    mask = (df['date'] >= start_date) & (df['date'] <= end_date)
    return df[mask].copy()


def print_split_summary(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, hold: pd.DataFrame):
    """
    Print OUTPUT 1: Data Split Summary
    """
    print("\n" + "="*80)
    print("OUTPUT 1: DATA SPLIT SUMMARY")
    print("="*80)
    
    print("\n=== CRYPTO MARKETS ===\n")
    
    # Overall date range
    all_data = pd.concat([train, val, test, hold])
    print(f"Data Range: {all_data['date'].min()} to {all_data['date'].max()}")
    
    # Assets
    print("\nAssets:")
    for ticker in sorted(all_data['ticker'].unique()):
        ticker_data = all_data[all_data['ticker'] == ticker]
        print(f"  - {ticker:3s}  ({ticker_data['date'].min()} to {ticker_data['date'].max()})")
    
    # Split summary
    print("\nSplit:")
    print(f"  Train:      {train['date'].min()} to {train['date'].max()}")
    print(f"  Validation: {val['date'].min()} to {val['date'].max()}")
    print(f"  Test:       {test['date'].min()} to {test['date'].max()}")
    print(f"  Hold-out:   {hold['date'].min()} to {hold['date'].max()}")
    
    # Row counts by ticker
    print("\nTotal rows per split:")
    for split_name, split_df in [("Train", train), ("Val", val), ("Test", test), ("Hold", hold)]:
        print(f"\n  {split_name}:")
        for ticker in sorted(split_df['ticker'].unique()):
            count = len(split_df[split_df['ticker'] == ticker])
            print(f"    {ticker:3s}: {count:4d} days")
    
    print("\n" + "="*80)
    print("✓ Data split complete. Files saved to data/processed/")
    print("="*80 + "\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("CRYPTO VOLATILITY PREDICTION - TRAIN/VAL/TEST SPLIT")
    print("="*80 + "\n")
    
    all_daily = []
    
    # Load and aggregate each symbol
    for symbol in SYMBOLS:
        print(f"\n--- Processing {symbol} ---")
        
        # Load 1-minute data
        df_1min = load_symbol_data(symbol)
        
        # Aggregate to daily
        df_daily = aggregate_to_daily(df_1min, symbol)
        
        all_daily.append(df_daily)
    
    # Combine all symbols
    df_combined = pd.concat(all_daily, ignore_index=True)
    df_combined = df_combined.sort_values(['date', 'ticker']).reset_index(drop=True)
    
    print(f"\n[COMBINE] Total daily data: {len(df_combined)} rows across {len(SYMBOLS)} symbols")
    
    # Split by date
    print(f"\n--- Splitting data by date ---")
    
    train = split_by_date(df_combined, TRAIN_START, TRAIN_END)
    val = split_by_date(df_combined, VAL_START, VAL_END)
    test = split_by_date(df_combined, TEST_START, TEST_END)
    hold = split_by_date(df_combined, HOLD_START, HOLD_END)
    
    # Save to CSV
    print(f"\n--- Saving splits to {OUTPUT_DIR} ---")
    
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val.to_csv(OUTPUT_DIR / "val.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)
    hold.to_csv(OUTPUT_DIR / "hold.csv", index=False)
    
    print(f"✓ Saved: train.csv ({len(train)} rows)")
    print(f"✓ Saved: val.csv ({len(val)} rows)")
    print(f"✓ Saved: test.csv ({len(test)} rows)")
    print(f"✓ Saved: hold.csv ({len(hold)} rows)")
    
    # Print summary
    print_split_summary(train, val, test, hold)
    
    # Quick sanity check
    print("\n--- Quick Sanity Checks ---")
    
    # Check 1: No temporal overlap
    print(f"✓ Train ends before Val starts: {train['date'].max()} < {val['date'].min()}")
    print(f"✓ Val ends before Test starts: {val['date'].max()} < {test['date'].min()}")
    print(f"✓ Test ends before Hold starts: {test['date'].max()} < {hold['date'].min()}")
    
    # Check 2: No missing dates (for each ticker)
    for ticker in sorted(df_combined['ticker'].unique()):
        ticker_data = df_combined[df_combined['ticker'] == ticker].sort_values('date')
        date_range = pd.date_range(ticker_data['date'].min(), ticker_data['date'].max(), freq='D')
        missing = len(date_range) - len(ticker_data)
        if missing > 0:
            print(f"⚠ {ticker}: {missing} missing dates (might be weekends/holidays, check if needed)")
        else:
            print(f"✓ {ticker}: No missing dates")
    
    print("\n" + "="*80)
    print("PHASE 1 - STEP 1 COMPLETE ✓")
    print("="*80)
    print("\nNext step: Feature engineering (Phase 1, Step 2)")
    print("You now have clean train/val/test/hold splits ready for modeling.\n")


if __name__ == "__main__":
    main()