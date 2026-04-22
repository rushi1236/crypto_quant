#!/usr/bin/env python3
"""
scripts/fetch_missing_days.py

Reads a CSV of missing dates (symbol,date) and re-fetches each day's 1m OHLCV
into data/ohlcv/<SYMBOL-SLUG>/<YYYY-MM-DD>.parquet, appending manifest rows.

Usage:
  # default: reads missing_dates.csv in repo root
  python3 scripts/fetch_missing_days.py

  # process only first 50 rows
  python3 scripts/fetch_missing_days.py --limit 50

  # dry-run (list tasks but don't write)
  python3 scripts/fetch_missing_days.py --dry --limit 10

  # custom input file, throttle with rate multiplier
  python3 scripts/fetch_missing_days.py --input-file missing_dates.to_fetch.csv --rate-mult 1.5
"""
from __future__ import annotations
import argparse
import csv
import time
import tempfile
import os
import traceback
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Tuple, List

import pandas as pd
import ccxt

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MISSING = REPO_ROOT / "missing_dates.csv"
OUT_DIR = REPO_ROOT / "data" / "ohlcv"
MANIFEST_CSV = REPO_ROOT / "data" / "manifest" / "manifest.csv"

TIMEFRAME = "1m"
LIMIT = 1000
MAX_RETRIES = 6
DEFAULT_RATE_MULT = 1.0

# -------- helpers --------
def dt_to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)

def slug(symbol: str) -> str:
    return symbol.replace("/", "-")

def append_manifest_row(row: dict):
    header = ["symbol", "date", "path", "rows", "min_ts_utc", "max_ts_utc", "size_bytes", "status", "notes"]
    write_header = not MANIFEST_CSV.exists()
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        w.writerow([row.get(h, "") for h in header])

def write_parquet_atomic(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".parquet", dir=str(out_path.parent))
    os.close(tmp_fd)
    try:
        # let pandas choose engine (pyarrow / fastparquet) installed in your env
        df.to_parquet(tmp_path, index=False)
        Path(tmp_path).rename(out_path)
    finally:
        if Path(tmp_path).exists():
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

def init_exchange() -> ccxt.binance:
    ex = ccxt.binance({"enableRateLimit": True})
    try:
        ex.load_markets()
    except Exception:
        # ignore load failures (some CCXT versions/timeouts)
        pass
    return ex

def fetch_day_for_symbol(ex: ccxt.binance, symbol: str, day_start_dt: datetime, rate_mult: float) -> Optional[pd.DataFrame]:
    """
    Fetch all 1m candles strictly within the given UTC day_start_dt (00:00 -> next day).
    Returns DataFrame or None if no rows.
    """
    day_start = datetime(day_start_dt.year, day_start_dt.month, day_start_dt.day, 0, 0, 0)
    day_end = day_start + timedelta(days=1)
    day_start_ms = dt_to_ms(day_start)
    day_end_ms = dt_to_ms(day_end)
    cur = day_start_ms
    all_rows: List[List] = []

    while cur < day_end_ms:
        attempt = 0
        got = False
        while attempt < MAX_RETRIES and not got:
            try:
                batch = ex.fetch_ohlcv(symbol, timeframe=TIMEFRAME, since=cur, limit=LIMIT)
                got = True
            except Exception as e:
                attempt += 1
                backoff = min(60, 2 ** attempt)
                print(f"[WARN] fetch {symbol} @{cur} attempt {attempt}: {e} -> sleep {backoff}s")
                time.sleep(backoff)
        if not got:
            print(f"[ERROR] failed to fetch {symbol} @{cur} after {MAX_RETRIES} retries")
            break
        if not batch:
            # no more data available from exchange for this day
            break
        all_rows.extend(batch)
        last_ts = batch[-1][0]
        # advance past last candle returned
        cur = last_ts + 60 * 1000
        # throttle using exchange rateLimit and multiplier
        rate_limit_ms = getattr(ex, "rateLimit", 1200)
        sleep_sec = (rate_limit_ms / 1000.0) * rate_mult
        time.sleep(sleep_sec)

    if not all_rows:
        return None

    df = pd.DataFrame(all_rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts_utc"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    # strict day filter
    df = df[(df["ts"] >= day_start_ms) & (df["ts"] < day_end_ms)]
    df = df.drop_duplicates(subset="ts").reset_index(drop=True)
    return df

# -------- main --------
def load_tasks(input_file: Path) -> List[Tuple[str, str]]:
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    tasks: List[Tuple[str, str]] = []
    with open(input_file, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            s = (row.get("symbol") or "").strip()
            d = (row.get("date") or "").strip()
            if not s or not d:
                continue
            tasks.append((s, d))
    return tasks

def main(
    input_file: Path = DEFAULT_MISSING,
    limit: Optional[int] = None,
    start_index: int = 0,
    dry: bool = False,
    rate_mult: float = DEFAULT_RATE_MULT,
    filter_symbol: Optional[str] = None,
):
    tasks = load_tasks(input_file)
    if filter_symbol:
        tasks = [t for t in tasks if t[0] == filter_symbol]
    total = len(tasks)
    if start_index >= total:
        print(f"start_index {start_index} >= total tasks {total}; nothing to do.")
        return
    tasks = tasks[start_index : None if limit is None else start_index + limit]
    print(f"[INFO] processing {len(tasks)} tasks (total in file={total}) start_index={start_index} limit={limit} dry={dry} rate_mult={rate_mult}")

    ex = init_exchange()

    for i, (sym, date_s) in enumerate(tasks, start=start_index):
        out_path = OUT_DIR / slug(sym) / f"{date_s}.parquet"
        if out_path.exists():
            print(f"[SKIP] {out_path} exists (i={i})")
            continue
        try:
            day_dt = datetime.fromisoformat(date_s)
        except Exception as e:
            print(f"[ERROR] bad date format for {date_s}: {e} (skipping)")
            append_manifest_row({"symbol": sym, "date": date_s, "path": str(out_path), "rows": 0, "min_ts_utc": "", "max_ts_utc": "", "size_bytes": "", "status": "bad_date", "notes": str(e)})
            continue

        print(f"[FETCH] ({i}) {sym} -> {date_s}")
        if dry:
            continue

        try:
            df = fetch_day_for_symbol(ex, sym, day_dt, rate_mult)
        except Exception:
            tb = traceback.format_exc()
            print(f"[ERROR] exception during fetch {sym} {date_s}:\n{tb}")
            append_manifest_row({"symbol": sym, "date": date_s, "path": str(out_path), "rows": 0, "min_ts_utc": "", "max_ts_utc": "", "size_bytes": "", "status": "fetch_exception", "notes": "exception"})
            continue

        if df is None or df.empty:
            print(f"[EMPTY] {sym} {date_s}")
            append_manifest_row({"symbol": sym, "date": date_s, "path": str(out_path), "rows": 0, "min_ts_utc": "", "max_ts_utc": "", "size_bytes": "", "status": "empty", "notes": "no_data"})
            continue

        try:
            write_parquet_atomic(df[["ts", "open", "high", "low", "close", "volume", "ts_utc"]], out_path)
            size = out_path.stat().st_size if out_path.exists() else ""
            append_manifest_row({
                "symbol": sym,
                "date": date_s,
                "path": str(out_path),
                "rows": len(df),
                "min_ts_utc": str(df["ts_utc"].min()),
                "max_ts_utc": str(df["ts_utc"].max()),
                "size_bytes": size,
                "status": "ok",
                "notes": ""
            })
            print(f"[WROTE] {out_path} rows={len(df)}")
        except Exception as e:
            print(f"[ERROR] write failed for {out_path}: {e}")
            append_manifest_row({"symbol": sym, "date": date_s, "path": str(out_path), "rows": len(df) if df is not None else 0, "min_ts_utc": "", "max_ts_utc": "", "size_bytes": "", "status": "write_error", "notes": str(e)})

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fetch missing daily 1m OHLCV rows and write per-day parquet files")
    p.add_argument("--input-file", type=Path, default=DEFAULT_MISSING, help="CSV file with header symbol,date (default: missing_dates.csv)")
    p.add_argument("--limit", type=int, default=None, help="Process only first N tasks (after start-index)")
    p.add_argument("--start-index", type=int, default=0, help="Start processing at this 0-based task index")
    p.add_argument("--dry", action="store_true", help="Dry-run: list tasks but do not fetch/write")
    p.add_argument("--rate-mult", type=float, default=DEFAULT_RATE_MULT, help="Multiply exchange.rateLimit (increase to slow down)")
    p.add_argument("--symbol", type=str, default=None, help="Optional: process only this symbol (exact match like 'BTC/USDT')")
    args = p.parse_args()

    main(
        input_file=args.input_file,
        limit=args.limit,
        start_index=args.start_index,
        dry=args.dry,
        rate_mult=args.rate_mult,
        filter_symbol=args.symbol,
    )


