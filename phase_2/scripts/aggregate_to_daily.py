
#!/usr/bin/env python3
"""
Daily OHLCV Aggregation Script
==============================

Purpose:
    Transforms 1-minute candles to daily bars for all crypto assets.
    
Input:
    - data/ohlcv/{ASSET}-USDT/{YYYY-MM-DD}.parquet (1-min candles)
    
Output:
    - data/aggregates/{ASSET}-USDT_daily.parquet (daily bars)
    - data/aggregates/aggregation_report.md (validation summary)

Usage:
    python scripts/01_aggregate_to_daily.py
    
Configuration:
    Reads from schema/aggregate.yaml for asset list and date ranges.

Author: Rushi
Phase: 2 - Week 1
"""

import polars as pl
from pathlib import Path
from datetime import datetime
import yaml
import logging
import time

# ============================================================================
# LOGGING SETUP
# ============================================================================

# Ensure logs directory exists
logs_dir = Path(__file__).parent.parent / 'logs'
logs_dir.mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(logs_dir / 'aggregation.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION LOADING
# ============================================================================

def load_config(config_path: str) -> dict:
    """Load YAML configuration file
    
    Args:
        config_path: Relative path to config file from project root
        
    Returns:
        dict: Parsed YAML configuration
    """
    script_dir = Path(__file__).parent.parent
    config_file = script_dir / config_path
    
    assert config_file.exists(), f"Config file not found: {config_file}"
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_file}")
    return config

# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def validate_daily_data(daily: pl.DataFrame, asset: str) -> dict:
    """Validate aggregated daily data for consistency
    
    Args:
        daily: Aggregated daily DataFrame
        asset: Asset name for logging
        
    Returns:
        dict: Validation results with issues list
    """
    issues = []
    
    # Check 1: OHLC consistency
    invalid_ohlc = daily.filter(
        (pl.col('high') < pl.col('open')) |
        (pl.col('high') < pl.col('close')) |
        (pl.col('low') > pl.col('open')) |
        (pl.col('low') > pl.col('close')) |
        (pl.col('open') <= 0) |
        (pl.col('close') <= 0)
    )
    
    if len(invalid_ohlc) > 0:
        issues.append(f"OHLC inconsistency: {len(invalid_ohlc)} rows")
        logger.warning(f"{asset}: Found {len(invalid_ohlc)} rows with OHLC inconsistencies")
    
    # Check 2: Duplicate dates
    duplicates = daily.group_by('date').agg(
        pl.len().alias('count')
    ).filter(pl.col('count') > 1)
    
    if len(duplicates) > 0:
        issues.append(f"Duplicate dates: {len(duplicates)}")
        logger.warning(f"{asset}: Found {len(duplicates)} duplicate dates")
    
    # Check 3: Low candle count (quality check)
    low_candle_count = daily.filter(pl.col('num_candles') < 1000)
    
    if len(low_candle_count) > 0:
        issues.append(f"Low candle count: {len(low_candle_count)} days <1000 candles")
        logger.warning(f"{asset}: {len(low_candle_count)} days have <1000 candles (exchange downtime?)")
    
    return {
        'asset': asset,
        'total_rows': len(daily),
        'issues': issues,
        'valid': len(issues) == 0
    }

# ============================================================================
# REPORTING
# ============================================================================

def generate_report(validation_results: list, output_dir: Path) -> None:
    """Generate markdown summary report
    
    Args:
        validation_results: List of validation result dicts
        output_dir: Directory to save report
    """
    report = []
    report.append("# Data Aggregation Report\n")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    # Summary
    report.append("## Summary\n")
    report.append(f"- Total assets processed: {len(validation_results)}\n")
    
    total_rows = sum(r['total_rows'] for r in validation_results)
    report.append(f"- Total daily rows created: {total_rows}\n")
    
    assets_with_issues = sum(1 for r in validation_results if not r['valid'])
    report.append(f"- Assets with validation issues: {assets_with_issues}\n\n")
    
    # Asset Details
    report.append("## Asset Details\n\n")
    
    for result in validation_results:
        report.append(f"### {result['asset']}\n")
        report.append(f"- Rows: {result['total_rows']}\n")
        
        if result['valid']:
            report.append("- Status: ✅ All validations passed\n\n")
        else:
            report.append("- Status: ⚠️  Issues found:\n")
            for issue in result['issues']:
                report.append(f"  - {issue}\n")
            report.append("\n")
    
    # Write report
    report_path = output_dir / 'aggregation_report.md'
    report_path.write_text(''.join(report))
    
    logger.info(f"Report saved to: {report_path}")

# ============================================================================
# CORE AGGREGATION LOGIC
# ============================================================================

def aggregate_asset(
    asset: str,
    start_date: str,
    end_date: str,
    base_input_dir: Path,
    base_output_dir: Path,
) -> tuple[pl.DataFrame, dict]:
    """Aggregate 1-minute data to daily for single asset
    
    Args:
        asset: Asset ticker (e.g., 'BTC-USDT')
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        base_input_dir: Base directory for input data
        base_output_dir: Base directory for output data
        
    Returns:
        tuple: (aggregated DataFrame, validation results dict)
    """
    
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_dt = datetime.strptime(end_date, '%Y-%m-%d')
    
    # ASSERTION 1: Date range sanity
    assert start_dt <= end_dt, f"{asset}: start_date {start_date} is after end_date {end_date}"
    
    # Generate date range
    dates_df = pl.DataFrame({
        "date": pl.date_range(start_dt, end_dt, interval='1d', eager=True)
    })
    dates = dates_df["date"].to_list()
    
    logger.info(f"{asset}: Processing {len(dates)} days from {start_date} to {end_date}")
    
    # Load files with error handling
    all_dfs = []
    missing_dates = []
    
    for date in dates:
        file_path = base_input_dir / asset / f"{date}.parquet"
        
        try:
            df = pl.read_parquet(file_path)
            
            # Drop ts_utc if it exists (redundant)
            if 'ts_utc' in df.columns:
                df = df.drop('ts_utc')
            
            all_dfs.append(df)
            
        except FileNotFoundError:
            logger.warning(f"{asset}: Missing file for {date}")
            missing_dates.append(str(date))
            continue
    
    # ASSERTION 2: At least some data loaded
    assert len(all_dfs) > 0, f"{asset}: No data files found in date range {start_date} to {end_date}"
    
    logger.info(f"{asset}: Loaded {len(all_dfs)} files, skipped {len(missing_dates)} missing")
    
    # Concatenate all dataframes
    combined = pl.concat(all_dfs)
    
    # ASSERTION 3: Combined data not empty
    assert len(combined) > 0, f"{asset}: Combined data is empty after loading files"
    
    # Add datetime and date columns
    combined = combined.with_columns(
        pl.from_epoch(pl.col('ts'), time_unit='ms').alias('datetime')
    ).with_columns(
        pl.col('datetime').cast(pl.Date).alias('date')
    )
    
    # Aggregate to daily
    daily = combined.group_by('date').agg([
        pl.col('open').first(),
        pl.col('high').max(),
        pl.col('low').min(),
        pl.col('close').last(),
        pl.col('volume').sum(),
        pl.len().alias('num_candles')
    ]).sort('date')
    
    # ASSERTION 4: Aggregated data not empty
    assert len(daily) > 0, f"{asset}: Aggregation resulted in 0 rows"
    
    # ASSERTION 5: No negative prices
    assert (daily['open'] > 0).all(), f"{asset}: Found negative or zero open prices"
    assert (daily['close'] > 0).all(), f"{asset}: Found negative or zero close prices"
    
    # ASSERTION 6: OHLC sanity (high >= max(open, close), low <= min(open, close))
    assert (
        (daily['high'] >= daily['open']) & 
        (daily['high'] >= daily['close'])
    ).all(), f"{asset}: Found high < open or high < close"
    
    assert (
        (daily['low'] <= daily['open']) & 
        (daily['low'] <= daily['close'])
    ).all(), f"{asset}: Found low > open or low > close"
    
    # Validate before saving
    validation = validate_daily_data(daily, asset)
    
    if not validation['valid']:
        logger.warning(f"{asset}: Validation issues - {validation['issues']}")
    
    # Save output
    output_file = base_output_dir / f'{asset}_daily.parquet'
    daily.write_parquet(output_file)
    
    logger.info(f"{asset}: Saved {len(daily)} rows to {output_file.name}")
    
    return daily, validation

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main aggregation workflow"""
    
    start_time = time.time()
    
    print("="*80)
    print("DAILY OHLCV AGGREGATION SCRIPT")
    print("="*80)
    
    # Setup paths
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # Load config
    config = load_config('schema/aggregate.yaml')
    
    logger.info(f"Config version: {config['aggregation']['version']}")
    
    assets = config['aggregation']['input']['assets']
    date_ranges = config['aggregation']['input']['date_ranges']
    
    logger.info(f"Assets to process: {len(assets)}")
    
    # Setup directories
    base_input = project_root / config["aggregation"]["input"]["base_dir"]
    base_output = project_root / config["aggregation"]["output"]["base_dir"]
    
    # Ensure output directory exists
    base_output.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {base_output}")
    
    # Process all assets
    validation_results = []
    
    for i, asset in enumerate(assets, 1):
        print(f"\n{'='*80}")
        logger.info(f"[{i}/{len(assets)}] Processing: {asset}")
        print(f"{'='*80}")
        
        start = date_ranges[asset]['start']
        end = date_ranges[asset]['end']
        
        try:
            result, validation = aggregate_asset(
                asset, start, end, base_input, base_output
            )
            
            validation_results.append(validation)
            logger.info(f"{asset} complete: {result.shape[0]} daily rows created")
            
        except AssertionError as e:
            logger.error(f"{asset} failed validation: {e}")
            raise
        except Exception as e:
            logger.error(f"{asset} failed with error: {e}")
            raise
    
    # Generate summary report
    print(f"\n{'='*80}")
    logger.info("Generating summary report...")
    print(f"{'='*80}")
    
    generate_report(validation_results, base_output)
    
    # Performance summary
    elapsed = time.time() - start_time
    avg_time = elapsed / len(assets)
    
    logger.info(f"Total time: {elapsed:.1f}s ({avg_time:.1f}s per asset)")
    
    print(f"\n{'='*80}")
    logger.info("✅ ALL ASSETS PROCESSED SUCCESSFULLY")
    print(f"{'='*80}")
    logger.info(f"Output directory: {base_output}")
    logger.info(f"Total daily rows: {sum(r['total_rows'] for r in validation_results)}")


if __name__ == "__main__":
    main()