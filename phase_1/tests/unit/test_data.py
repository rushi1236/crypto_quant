from pathlib import Path

import pandas as pd


def _load_synthetic_symbol(split_module, monkeypatch, synthetic_1min_df):
    fake_file = Path("/virtual/BTC-USDT/2024-01-01.parquet")

    def fake_glob(self, pattern):
        return [fake_file]

    monkeypatch.setattr(split_module.Path, "glob", fake_glob)
    monkeypatch.setattr(split_module.pd, "read_parquet", lambda _: synthetic_1min_df.copy())
    return split_module.load_symbol_data("BTC-USDT")


def test_load_returns_dataframe(split_module, synthetic_1min_df, monkeypatch):
    df = _load_synthetic_symbol(split_module, monkeypatch, synthetic_1min_df)
    assert isinstance(df, pd.DataFrame) and not df.empty, "Crypto loader should return a non-empty DataFrame."


def test_required_columns_present(split_module, synthetic_1min_df, monkeypatch):
    df = _load_synthetic_symbol(split_module, monkeypatch, synthetic_1min_df)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    assert required.issubset(df.columns), "Crypto loader output should include the required OHLCV columns."


def test_aggregate_to_daily_outputs_one_row_per_day(split_module, synthetic_1min_df):
    daily = split_module.aggregate_to_daily(synthetic_1min_df.copy(), "BTC-USDT")
    assert len(daily) == 1 and daily.loc[0, "ticker"] == "BTC", "Daily aggregation should produce one BTC row for a one-day input."


def test_split_no_temporal_overlap(split_dfs):
    train, val, test, hold = split_dfs
    assert (
        pd.to_datetime(train["date"]).max() < pd.to_datetime(val["date"]).min()
        < pd.to_datetime(test["date"]).min()
        < pd.to_datetime(hold["date"]).min()
    ), "Crypto splits should be strictly ordered in time with no overlap."


def test_split_covers_all_rows(synthetic_daily_df, split_dfs):
    total_rows = sum(len(df) for df in split_dfs)
    assert total_rows == len(synthetic_daily_df), "Crypto splits should cover every synthetic daily row exactly once."


def test_crypto_runs_seven_days(synthetic_daily_df):
    weekend_rows = (pd.to_datetime(synthetic_daily_df["date"]).dt.dayofweek >= 5).sum()
    assert weekend_rows > 0, "Crypto synthetic data should include weekend trading days."


def test_exclude_bad_dates_removed(split_dfs):
    combined = pd.concat(split_dfs, ignore_index=True).sort_values(["ticker", "date"])
    missing_days = 0
    for _, ticker_df in combined.groupby("ticker"):
        ticker_dates = pd.to_datetime(ticker_df["date"])
        expected = pd.date_range(ticker_dates.min(), ticker_dates.max(), freq="D")
        missing_days += len(expected.difference(pd.DatetimeIndex(ticker_dates)))
    assert missing_days == 0, "Crypto splits should preserve the documented 24/7 calendar with no bad-date gaps."


def test_tickers_consistent_across_splits(split_dfs):
    ticker_sets = [set(df["ticker"].unique()) for df in split_dfs]
    assert all(tickers == ticker_sets[0] for tickers in ticker_sets[1:]), "Crypto train/val/test/hold splits should contain the same ticker set."

