#!/usr/bin/env python3
"""
check_ohlcv.py
Audit OHLCV parquet files produced by the downloader.

Usage:
  python check_ohlcv.py --data-dir ../data/ohlcv --start 2025-11-29 --end 2025-12-29
"""

import argparse
from pathlib import Path
import pandas as pd
from datetime import datetime, timedelta
import sys

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--min-rows", type=int, default=1400)
    p.add_argument("--gap-tol-sec", type=int, default=65)
    p.add_argument("--jump-pct", type=float, default=0.10)
    return p.parse_args()

def ms_to_utc(ts_ms):
    return pd.to_datetime(ts_ms, unit='ms', utc=True)

def audit_file(path, min_rows, gap_tol_sec, jump_pct):
    try:
        df = pd.read_parquet(path)
    except Exception as e:
        return {"error": f"read_error: {e}"}

    if df.empty:
        return {"error": "empty"}

    r = {}
    r['rows'] = len(df)
    r['min_ts_ms'] = int(df['ts'].min())
    r['max_ts_ms'] = int(df['ts'].max())
    r['min_ts_utc'] = ms_to_utc(r['min_ts_ms'])
    r['max_ts_utc'] = ms_to_utc(r['max_ts_ms'])

    # duplicates
    r['dups'] = int(df['ts'].duplicated().sum())

    # gaps (in minutes)
    s = df.sort_values('ts')['ts']
    diffs = s.diff().dropna()
    gaps = diffs[diffs > (gap_tol_sec * 1000)]
    r['gaps_count'] = int(len(gaps))
    r['max_gap_min'] = float(diffs.max() / 60000)

    # extreme jumps
    df_sorted = df.sort_values('ts').reset_index(drop=True)
    price_changes = df_sorted['close'].pct_change().abs().fillna(0)
    r['extreme_jumps'] = int((price_changes > jump_pct).sum())

    # basic ohlc consistency (counts)
    invalid_high = int(((df['high'] < df['open']) | (df['high'] < df['close'])).sum())
    invalid_low = int(((df['low'] > df['open']) | (df['low'] > df['close'])).sum())
    r['bad_high_count'] = invalid_high
    r['bad_low_count'] = invalid_low

    # sanity flags
    r['ok_row_count'] = r['rows'] >= min_rows and r['rows'] <= 1450
    r['ok_no_dups'] = r['dups'] == 0
    r['ok_no_gaps'] = r['gaps_count'] == 0
    r['ok_no_extreme_jumps'] = r['extreme_jumps'] == 0
    r['ok_ohlc'] = (invalid_high == 0) and (invalid_low == 0)

    return r

def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    start = datetime.fromisoformat(args.start).date()
    end = datetime.fromisoformat(args.end).date()

    assets = sorted([p.name.replace('-USDT','') for p in data_dir.glob("*-USDT") if p.is_dir()])

    rows = []
    for asset in assets:
        asset_dir = data_dir / f"{asset}-USDT"
        current = start
        good_days = 0
        total_days = 0

        while current <= end:
            fp = asset_dir / f"{current}.parquet"
            total_days += 1
            day_summary = {
                "asset": asset,
                "date": str(current),
                "file": str(fp)
            }
            if not fp.exists():
                day_summary.update({"status": "missing"})
                rows.append(day_summary)
                current += timedelta(days=1)
                continue

            res = audit_file(fp, args.min_rows, args.gap_tol_sec, args.jump_pct)
            if 'error' in res:
                day_summary.update({"status": "error", **res})
            else:
                ok = all([res['ok_row_count'], res['ok_no_dups'], res['ok_no_gaps'], res['ok_ohlc']])
                day_summary.update({"status": "ok" if ok else "warn", **res})
                if ok:
                    good_days += 1

            rows.append(day_summary)
            current += timedelta(days=1)

        print(f"{asset}: {good_days}/{total_days} good days")

    df_out = pd.DataFrame(rows)
    csv_out = Path(args.data_dir) / "audit_summary.csv"
    df_out.to_csv(csv_out, index=False)
    print(f"\nDetailed CSV written to: {csv_out}")
    print("Quick failures (status != ok):")
    bad = df_out[df_out['status'] != 'ok']
    if not bad.empty:
        print(bad[['asset','date','status','rows','dups','gaps_count','extreme_jumps','bad_high_count','bad_low_count']].to_string(index=False))
    else:
        print("None — all good.")

if __name__ == "__main__":
    main()
