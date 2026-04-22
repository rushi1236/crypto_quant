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

TIMEFRAME = "1m"
LIMIT = 1000
EXPECTED_ROWS = 1440

DATA_DIR = "data/minute_parquet"
PROGRESS_FILE = "download_progress.json"
END_DATE = "2025-12-30"

FULL_HISTORY_ASSETS = {
    "ARB/USDT": "2023-03-23",
    "LDO/USDT": "2022-05-09",
    "SHIB/USDT": "2021-05-10",
    "BNB/USDT": "2020-01-01",
    "AVAX/USDT": "2020-01-01",
    "POL/USDT": "2020-01-01",
    "UNI/USDT": "2020-01-01",
    "AAVE/USDT": "2020-01-01",
}

GAP_ONLY_ASSETS = {
    "BTC/USDT": "2025-10-01",
    "ETH/USDT": "2025-10-01",
    "DOGE/USDT": "2025-10-01",
    "ADA/USDT": "2025-10-01",
    "SOL/USDT": "2025-10-01",
}

ALL_ASSETS = {**FULL_HISTORY_ASSETS, **GAP_ONLY_ASSETS}

# ======================================================
# SETUP
# ======================================================

exchange = ccxt.binance({
    "enableRateLimit": True,
    "options": {"defaultType": "spot"}
})

os.makedirs(DATA_DIR, exist_ok=True)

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
    start_dt = datetime(
        year=day.year,
        month=day.month,
        day=day.day,
        tzinfo=timezone.utc
    )
    start = int(start_dt.timestamp() * 1000)
    end = start + 24 * 60 * 60 * 1000
    return start, end


def parquet_path(symbol, day):
    d = os.path.join(DATA_DIR, symbol.replace("/", "-"))
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{day}.parquet")

# ======================================================
# FETCH ONE DAY (CORRECTLY)
# ======================================================

def fetch_day(symbol, day):
    start_ms, end_ms = day_bounds(day)
    since = start_ms
    rows = []

    while since < end_ms:
        candles = exchange.fetch_ohlcv(
            symbol,
            timeframe=TIMEFRAME,
            since=since,
            limit=LIMIT
        )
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
    end_date = datetime.strptime(END_DATE, "%Y-%m-%d").date()

    for symbol, start_str in ALL_ASSETS.items():
        print(f"\n📥 {symbol}")
        start_date = datetime.strptime(start_str, "%Y-%m-%d").date()
        day = start_date

        while day <= end_date:
            key = f"{symbol}_{day}"
            if key in progress:
                day += timedelta(days=1)
                continue

            print(f"  ⏱ {day}")
            df = fetch_day(symbol, day)

            if df is None or len(df) < 1400:
                print(f"  ❌ {day} failed ({0 if df is None else len(df)} rows)")
                day += timedelta(days=1)
                continue

            path = parquet_path(symbol, day)
            df.to_parquet(path, index=False)

            print(f"  ✅ {day} ({len(df)})")
            progress.add(key)
            save_progress(progress)

            day += timedelta(days=1)

    print("\n🎉 FULL-SCALE DATASET COMPLETE")

if __name__ == "__main__":
    main()
