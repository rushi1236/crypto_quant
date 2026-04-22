#!/usr/bin/env python3
"""
src/data_ingestion/data_ingestion.py (updated)

Long-lookback ingestion (default): per-symbol years set in LOOKBACK_YEARS.
Supports CLI flags to override behavior.

Usage:
  python3 src/data_ingestion/data_ingestion.py            # default: long-lookback (years)
  python3 src/data_ingestion/data_ingestion.py --smoke    # BTC only, 1 day (fast)
  python3 src/data_ingestion/data_ingestion.py --days 30  # force 30-day lookback for all symbols
  python3 src/data_ingestion/data_ingestion.py --symbols BTC/USDT,ETH/USDT

Notes:
 - Paths are repo-root relative (safe to run from any CWD).
 - Script skips existing parquet files so it is resumable.
"""

import ccxt
import pandas as pd
import time
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import csv
import tempfile
import os
import sys
import traceback

# -------- Path config (repo-root relative) --------
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "ohlcv"
MANIFEST_DIR = REPO_ROOT / "data" / "manifest"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_CSV = MANIFEST_DIR / "manifest.csv"

# -------- Default runtime config --------
TIMEFRAME = "1m"
LIMIT = 1000
RATE_MULT = 1.0  # multiply exchange.rateLimit
MAX_RETRIES = 5
SLEEP_ON_EMPTY = 0.5

# ----- Long lookback (years) -----
LOOKBACK_YEARS = {
    "BTC/USDT": 8,
    "ETH/USDT": 8,
    "ADA/USDT": 8,
    "DOGE/USDT": 8,
    "SOL/USDT": 5,
}

# optional known-launch overrides
LAUNCH_OVERRIDES = {
    "SOL/USDT": datetime(2020, 3, 16, 0, 0, 0),
}

# default symbol list (derived from LOOKBACK_YEARS keys)
DEFAULT_SYMBOLS = list(LOOKBACK_YEARS.keys())

# -------- Helpers --------

def init_exchange():
    ex = ccxt.binance({"enableRateLimit": True})
    try:
        ex.load_markets()
    except Exception:
        pass
    return ex


def slug(symbol: str) -> str:
    return symbol.replace("/", "-")


def dt_to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def ensure_pyarrow():
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


def write_parquet_atomic(df: pd.DataFrame, out_path: Path):
    """Write parquet atomically. Raises if write fails."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".parquet", dir=str(out_path.parent))
    os.close(tmp_fd)
    try:
        # let pandas pick engine (pyarrow preferred)
        df.to_parquet(tmp_path, index=False)
        Path(tmp_path).rename(out_path)
    finally:
        if Path(tmp_path).exists():
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass


def append_manifest_row(row: dict):
    header = ["symbol", "date", "path", "rows", "min_ts_utc", "max_ts_utc", "size_bytes", "status", "notes"]
    write_header = not MANIFEST_CSV.exists()
    with open(MANIFEST_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow([row.get(h, "") for h in header])


def validate_day_df(df: pd.DataFrame, day_start_ms: int, day_end_ms: int):
    """Return (ok: bool, notes: str)."""
    if df is None or df.empty:
        return False, "empty"
    if df["ts"].duplicated().any():
        return False, "duplicates"
    if ((df["ts"] % 60000) != 0).any():
        return False, "not_minute_aligned"
    if df["ts"].min() < day_start_ms or df["ts"].max() >= day_end_ms:
        return False, "out_of_range"
    if len(df) > 1440:
        return False, "too_many_rows"
    return True, ""

# -------- Main ingestion logic --------

def fetch_day_for_symbol(ex, symbol: str, day_start_dt: datetime):
    """Fetch all 1m candles for a strict UTC day (00:00 -> 00:00 next day).
    Returns DataFrame or None if no data.
    """
    day_start = datetime(day_start_dt.year, day_start_dt.month, day_start_dt.day, 0, 0, 0)
    day_end = day_start + timedelta(days=1)
    day_start_ms = dt_to_ms(day_start)
    day_end_ms = dt_to_ms(day_end)
    cur = day_start_ms
    all_rows = []
    while cur < day_end_ms:
        attempt = 0
        got = False
        while attempt < MAX_RETRIES and not got:
            try:
                batch = ex.fetch_ohlcv(symbol, timeframe=TIMEFRAME, since=cur, limit=LIMIT)
                got = True
            except Exception as e:
                attempt += 1
                backoff = 2 ** attempt
                print(f"[WARN] fetch error for {symbol} @ {cur} attempt {attempt}: {e} -> sleeping {backoff}s")
                time.sleep(backoff)
        if not got:
            print(f"[ERROR] failed to fetch {symbol} @ {cur} after {MAX_RETRIES} retries")
            break
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = batch[-1][0]
        cur = last_ts + 60 * 1000
        time.sleep((getattr(ex, "rateLimit", 1200) / 1000.0) * RATE_MULT)
    if not all_rows:
        return None
    df = pd.DataFrame(all_rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts_utc"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df[(df["ts"] >= day_start_ms) & (df["ts"] < day_end_ms)]
    df = df.drop_duplicates(subset="ts").reset_index(drop=True)
    return df


def ingest_all(smoke: bool = False, symbols: list | None = None, force_days: int | None = None):
    ex = init_exchange()
    now = datetime.utcnow().replace(second=0, microsecond=0)
    if symbols is None:
        symbols = DEFAULT_SYMBOLS

    for symbol in symbols:
        # compute start date
        if smoke:
            start_dt = now - timedelta(days=1)
        else:
            if force_days is not None:
                start_dt = now - timedelta(days=force_days)
            else:
                # long-lookback per-symbol
                if symbol in LAUNCH_OVERRIDES:
                    start_dt = LAUNCH_OVERRIDES[symbol]
                else:
                    years = LOOKBACK_YEARS.get(symbol, 1)
                    start_dt = now - timedelta(days=years * 365)

        day = start_dt.date()
        end_date = now.date()
        print(f"[INFO] symbol={symbol} start={start_dt.date()} end={end_date}")
        while day <= end_date:
            day_start_dt = datetime(day.year, day.month, day.day, 0, 0, 0)
            out_dir = OUT_DIR / slug(symbol)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{day_start_dt.strftime('%Y-%m-%d')}.parquet"
            if out_path.exists():
                print(f"[SKIP] {out_path} already exists")
                day = day + timedelta(days=1)
                continue
            print(f"[FETCH] {symbol} -> {day_start_dt.date()}")
            try:
                df = fetch_day_for_symbol(ex, symbol, day_start_dt)
            except Exception:
                print(f"[ERROR] exception during fetch for {symbol} {day_start_dt.date()}\n" + traceback.format_exc())
                append_manifest_row({
                    "symbol": symbol,
                    "date": day_start_dt.strftime("%Y-%m-%d"),
                    "path": str(out_path),
                    "rows": 0,
                    "min_ts_utc": "",
                    "max_ts_utc": "",
                    "size_bytes": "",
                    "status": "fetch_error",
                    "notes": "exception",
                })
                day = day + timedelta(days=1)
                continue

            status = "ok"
            notes = ""
            if df is None or df.empty:
                status = "empty"
                notes = "no_data"
                append_manifest_row({
                    "symbol": symbol,
                    "date": day_start_dt.strftime("%Y-%m-%d"),
                    "path": str(out_path),
                    "rows": 0,
                    "min_ts_utc": "",
                    "max_ts_utc": "",
                    "size_bytes": "",
                    "status": status,
                    "notes": notes,
                })
                day = day + timedelta(days=1)
                continue

            valid, vnotes = validate_day_df(df, dt_to_ms(day_start_dt), dt_to_ms(day_start_dt + timedelta(days=1)))
            if not valid:
                status = "invalid"
                notes = vnotes

            try:
                write_parquet_atomic(df[["ts", "open", "high", "low", "close", "volume", "ts_utc"]], out_path)
                size = out_path.stat().st_size if out_path.exists() else ""
            except Exception as e:
                status = "write_error"
                notes = str(e)
                size = ""
                print(f"[ERROR] write failed for {out_path} -> {e}")

            append_manifest_row({
                "symbol": symbol,
                "date": day_start_dt.strftime("%Y-%m-%d"),
                "path": str(out_path),
                "rows": len(df) if df is not None else 0,
                "min_ts_utc": str(df["ts_utc"].min()) if df is not None and not df.empty else "",
                "max_ts_utc": str(df["ts_utc"].max()) if df is not None and not df.empty else "",
                "size_bytes": size,
                "status": status,
                "notes": notes,
            })

            print(f"[WROTE] {out_path} rows={len(df) if df is not None else 0} status={status} notes={notes}")
            day = day + timedelta(days=1)


# -------- CLI --------

def parse_args():
    p = argparse.ArgumentParser(description="Ingest 1m OHLCV into per-symbol/day parquet files")
    p.add_argument("--smoke", action="store_true", help="smoke test (BTC only, last 1 day)")
    p.add_argument("--days", type=int, default=None, help="force lookback in days (overrides long-lookback)")
    p.add_argument("--symbols", type=str, default=None, help="comma-separated symbol list, e.g. 'BTC/USDT,ETH/USDT'")
    p.add_argument("--rate-mult", type=float, default=1.0, help="multiply exchange.rateLimit for throttling")
    return p.parse_args()


def main():
    if not ensure_pyarrow():
        print("[WARN] pyarrow not found — pandas.to_parquet may fail if no engine available. Install pyarrow for best results.")
    args = parse_args()
    global RATE_MULT
    RATE_MULT = float(args.rate_mult)

    symbols = None
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]

    if args.smoke:
        # enforce smoke behavior
        symbols = ["BTC/USDT"]
        ingest_all(smoke=True, symbols=symbols, force_days=1)
    else:
        ingest_all(smoke=False, symbols=symbols, force_days=args.days)


if __name__ == "__main__":
    main()
