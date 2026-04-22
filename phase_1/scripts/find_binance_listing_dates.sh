#!/usr/bin/env bash

SYMBOLS=(
  "BTC/USDT"
  "ETH/USDT"
  "DOGE/USDT"
  "ADA/USDT"
  "SOL/USDT"
  "BNB/USDT"
  "AVAX/USDT"
  "UNI/USDT"
  "AAVE/USDT"
  "LDO/USDT"
  "ARB/USDT"
  "SHIB/USDT"
  "POL/USDT"
)

START_DATE="2017-01-01"
END_DATE="2025-12-31"

for SYMBOL in "${SYMBOLS[@]}"; do
  echo "🔍 Searching ACTUAL listing date for $SYMBOL"

  python - <<PY
import ccxt
from datetime import datetime, timedelta, timezone

exchange = ccxt.binance({
    "enableRateLimit": True,
    "options": {"defaultType": "spot"}
})

symbol = "$SYMBOL"
start = datetime.strptime("$START_DATE", "%Y-%m-%d").date()
end   = datetime.strptime("$END_DATE", "%Y-%m-%d").date()

day = start
found = False

while day <= end:
    day_start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    day_end   = day_start + timedelta(days=1)

    since_ms = int(day_start.timestamp() * 1000)

    try:
        candles = exchange.fetch_ohlcv(
            symbol,
            timeframe="1m",
            since=since_ms,
            limit=1
        )

        if candles:
            first_ts = candles[0][0]
            first_dt = datetime.fromtimestamp(first_ts / 1000, tz=timezone.utc)

            # 🔑 THIS IS THE IMPORTANT CHECK
            if day_start <= first_dt < day_end:
                print(f"✅ {symbol} ACTUAL listing date: {day}")
                found = True
                break

    except Exception:
        pass

    day += timedelta(days=1)

if not found:
    print(f"❌ {symbol} no listing found")
PY

  echo "----------------------------------------"
done
