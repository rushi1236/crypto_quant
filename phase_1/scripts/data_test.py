"""
Test Data Acquisition Script
Downloads last 30 days of 1-minute OHLCV data for crypto assets from Binance.

Purpose: Validate download logic before full multi-year acquisition.

Run from: ~/crypto/scripts/
Output: ~/crypto/data/ohlcv/SYMBOL-USDT/YYYY-MM-DD.parquet

Author: Rushi
Phase: 2 - Data Acquisition Test
"""

import ccxt
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import time
import sys
from collections import defaultdict

# ============================================================================
# CONFIGURATION
# ============================================================================

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATA_DIR = PROJECT_ROOT / "data" / "ohlcv"

ASSETS = [
    'BTC', 'ETH', 'SOL', 'DOGE', 'ADA',
    'BNB', 'AVAX', 'POL', 'UNI', 'AAVE', 'LDO', 'ARB', 'SHIB'
]

END_DATE = datetime(2025, 12, 29)
START_DATE = END_DATE - timedelta(days=30)

MAX_RETRIES = 3
RETRY_DELAY = 5
RATE_LIMIT_DELAY = 0.5

EXPECTED_ROWS_PER_DAY = 1440
MIN_ROWS_THRESHOLD = 1400

# ============================================================================
# BINANCE CLIENT
# ============================================================================

def init_binance_client():
    try:
        return ccxt.binance({
            'enableRateLimit': True,
            'options': {'defaultType': 'spot'}
        })
    except Exception as e:
        print(f"❌ Failed to initialize Binance client: {e}")
        sys.exit(1)

# ============================================================================
# DATA DOWNLOAD (PAGINATED & SAFE)
# ============================================================================

def download_day_data(exchange, symbol, date, attempt=1):
    pair = f"{symbol}/USDT"

    start_ts = int(date.timestamp() * 1000)
    end_ts = start_ts + 24 * 60 * 60 * 1000

    all_rows = []
    since = start_ts

    try:
        while since < end_ts:
            ohlcv = exchange.fetch_ohlcv(
                pair,
                timeframe='1m',
                since=since,
                limit=1000
            )

            if not ohlcv:
                break

            all_rows.extend(ohlcv)
            last_open_ts = ohlcv[-1][0]
            since = last_open_ts + 1

            time.sleep(RATE_LIMIT_DELAY)

            if last_open_ts >= end_ts:
                break

        if not all_rows:
            print(f"  ⚠️  No data for {symbol} on {date.date()}")
            return None

        df = pd.DataFrame(
            all_rows,
            columns=['ts', 'open', 'high', 'low', 'close', 'volume']
        )

        df = df[(df['ts'] >= start_ts) & (df['ts'] < end_ts)]
        df = df.drop_duplicates(subset='ts').sort_values('ts')

        return df

    except (ccxt.RateLimitExceeded, ccxt.NetworkError) as e:
        if attempt < MAX_RETRIES:
            print(f"  ⏳ Retry {attempt}/{MAX_RETRIES} for {symbol} on {date.date()}")
            time.sleep(RETRY_DELAY)
            return download_day_data(exchange, symbol, date, attempt + 1)
        print(f"  ❌ Failed after retries: {e}")
        return None

    except Exception as e:
        print(f"  ❌ Unexpected error for {symbol} on {date.date()}: {e}")
        return None

# ============================================================================
# SAVE
# ============================================================================

def save_day_parquet(df, symbol, date):
    symbol_dir = DATA_DIR / f"{symbol}-USDT"
    symbol_dir.mkdir(parents=True, exist_ok=True)

    file_path = symbol_dir / f"{date.date()}.parquet"
    df.to_parquet(file_path, index=False, engine='pyarrow')
    return file_path

# ============================================================================
# VALIDATION (UNCHANGED)
# ============================================================================

def validate_file_count(symbol, start_date, end_date):
    symbol_dir = DATA_DIR / f"{symbol}-USDT"
    missing = []

    current = start_date
    while current <= end_date:
        if not (symbol_dir / f"{current.date()}.parquet").exists():
            missing.append(current.date())
        current += timedelta(days=1)

    return len(missing) == 0, missing

def validate_row_counts(symbol, start_date, end_date):
    symbol_dir = DATA_DIR / f"{symbol}-USDT"
    issues = []

    current = start_date
    while current <= end_date:
        path = symbol_dir / f"{current.date()}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            if len(df) < MIN_ROWS_THRESHOLD:
                issues.append(f"{current.date()}: {len(df)} rows")
        current += timedelta(days=1)

    return len(issues) == 0, issues

def validate_duplicates(symbol, start_date, end_date):
    symbol_dir = DATA_DIR / f"{symbol}-USDT"
    issues = []

    current = start_date
    while current <= end_date:
        path = symbol_dir / f"{current.date()}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            dups = df['ts'].duplicated().sum()
            if dups > 0:
                issues.append(f"{current.date()}: {dups} duplicates")
        current += timedelta(days=1)

    return len(issues) == 0, issues

def validate_missing_minutes(symbol, start_date, end_date):
    symbol_dir = DATA_DIR / f"{symbol}-USDT"
    issues = []

    current = start_date
    while current <= end_date:
        path = symbol_dir / f"{current.date()}.parquet"
        if path.exists():
            df = pd.read_parquet(path).sort_values('ts')
            gaps = df['ts'].diff()
            bad = gaps[gaps > 65000]
            if len(bad) > 0:
                issues.append(f"{current.date()}: {len(bad)} gaps")
        current += timedelta(days=1)

    return len(issues) == 0, issues

def validate_ohlc_consistency(symbol, start_date, end_date):
    symbol_dir = DATA_DIR / f"{symbol}-USDT"
    issues = []

    current = start_date
    while current <= end_date:
        path = symbol_dir / f"{current.date()}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            if ((df['high'] < df[['open', 'close']].max(axis=1)).any()):
                issues.append(f"{current.date()}: invalid high")
            if ((df['low'] > df[['open', 'close']].min(axis=1)).any()):
                issues.append(f"{current.date()}: invalid low")
        current += timedelta(days=1)

    return len(issues) == 0, issues

def run_all_validations(symbol, start_date, end_date):
    v1, i1 = validate_file_count(symbol, start_date, end_date)
    v2, i2 = validate_row_counts(symbol, start_date, end_date)
    v3, i3 = validate_duplicates(symbol, start_date, end_date)
    v4, i4 = validate_missing_minutes(symbol, start_date, end_date)
    v5, i5 = validate_ohlc_consistency(symbol, start_date, end_date)

    return {
        'symbol': symbol,
        'validations': {
            'file_count': v1,
            'row_counts': v2,
            'duplicates': v3,
            'missing_minutes': v4,
            'ohlc': v5
        },
        'all_passed': all([v1, v2, v3, v4, v5])
    }

# ============================================================================
# MAIN
# ============================================================================

def main():
    exchange = init_binance_client()
    stats = defaultdict(int)

    for asset in ASSETS:
        print(f"\n📥 {asset}")
        current = START_DATE
        while current <= END_DATE:
            df = download_day_data(exchange, asset, current)
            if df is not None:
                save_day_parquet(df, asset, current)
                print(f"  ✅ {current.date()} ({len(df)})")
                stats[asset] += 1
            else:
                print(f"  ❌ {current.date()}")
            current += timedelta(days=1)

    print("\nVALIDATION RESULTS")
    for asset in ASSETS:
        result = run_all_validations(asset, START_DATE, END_DATE)
        status = "PASS" if result['all_passed'] else "FAIL"
        print(f"{asset}: {status}")

if __name__ == "__main__":
    main()
