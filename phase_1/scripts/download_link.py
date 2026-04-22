#!/usr/bin/env python3

import ccxt
import pandas as pd
import os
import json
import time
from datetime import datetime, timedelta, timezone

# ======================================================
# CONFIG
# ======================================================

SYMBOL = "LINK/USDT"
START_DATE = "2020-01-01"
END_DATE = "2025-12-30"   # change if needed

TIMEFRAME = "1m"
LIMIT = 1000
EXPECTED_ROWS = 1440

DATA_DIR = "data/minute_parquet/LINK-USDT"
PROGRESS_FILE = "download_link_progress.json"

MAX_RETRIES = 5
RETRY_DELAY = 5  # seconds

# ======================================================
# SETUP
# ======================================================

os.makedirs(DATA_DIR, exist_ok=True)

exchange = ccxt.binance({
    "enableRateLimit": True,
    "options": {"defaultType": "spot"}
})

# ======================================================
# HELPERS
# ======================================================

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return set(json.load(f))
    return set()

def save_progress(p):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(sorted(list(p)), f, indent=2)

def day_bounds(day):
    start_dt = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = start_ms + 24 * 60 * 60 * 1000
    return start_ms, end_ms

def parquet_path(day):
    return os.path.join(DATA_DIR, f"{day}.parquet")

# ======================================================
# FETCH ONE DAY (PAGINATED + RETRIES)
# ======================================================

def fetch_day(symbol, day):
    start_ms, end_ms = day_bounds(day)
    since = start_ms
    rows = []

    while since < end_ms:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                candles = exchange.fetch_ohlcv(
                    symbol,
                    timeframe=TIMEFRAME,
                    since=since,
                    limit=LIMIT
                )
                break
            except ccxt.RequestTimeout:
                print(f"    ⏳ timeout, retry {attempt}/{MAX_RETRIES}")
                time.sleep(RETRY_DELAY)
        else:
            raise RuntimeError("Too many timeouts")

        if not candles:
            break

        for c in candles:
            if c[0] >= end_ms:
                break
            rows.append(c)

        since = candles[-1][0] + 1
        time.sleep(exchange.rateLimit / 1000)

    if not rows:
        return None

    df = pd.DataFrame(
        rows,
        columns=["ts", "open", "high", "low", "close", "volume"]
    )

    df = df.drop_duplicates(subset="ts").sort_values("ts")
    return df

# ======================================================
# MAIN
# ======================================================

def main():
    progress = load_progress()

    start_date = datetime.strptime(START_DATE, "%Y-%m-%d").date()
    end_date = datetime.strptime(END_DATE, "%Y-%m-%d").date()

    print(f"\n📥 Downloading {SYMBOL}")
    print(f"📅 Range: {START_DATE} → {END_DATE}\n")

    day = start_date
    while day <= end_date:
        key = str(day)

        if key in progress:
            day += timedelta(days=1)
            continue

        print(f"  ⏱ {day}")
        df = fetch_day(SYMBOL, day)

        if df is None or len(df) < 1400:
            print(f"  ❌ {day} failed ({0 if df is None else len(df)} rows)")
            day += timedelta(days=1)
            continue

        path = parquet_path(day)
        df.to_parquet(path, index=False)

        print(f"  ✅ {day} ({len(df)})")
        progress.add(key)
        save_progress(progress)

        day += timedelta(days=1)

    print("\n🎉 LINK/USDT download complete")

if __name__ == "__main__":
    main()
