"""
Shared fixtures for Crypto Phase 1 tests.
All fixtures use synthetic in-memory data and safe module imports.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

SYMBOLS = ["BTC-USDT", "ETH-USDT", "SOL-USDT"]
TICKERS = ["BTC", "ETH", "SOL"]


def _import_project_module(module_name: str):
    original_mkdir = Path.mkdir

    def safe_mkdir(self, mode=0o777, parents=False, exist_ok=False):
        try:
            return original_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)
        except OSError:
            return None

    Path.mkdir = safe_mkdir
    try:
        sys.modules.pop(module_name, None)
        return importlib.import_module(module_name)
    finally:
        Path.mkdir = original_mkdir


@pytest.fixture(scope="session")
def split_module():
    return _import_project_module("train_val_test_split")


@pytest.fixture(scope="session")
def feature_module():
    return _import_project_module("feature_engineering")


@pytest.fixture(scope="session")
def model_module():
    return _import_project_module("model_training")


@pytest.fixture(scope="session")
def backtesting_module():
    return _import_project_module("backtesting")


@pytest.fixture(scope="session")
def synthetic_1min_df():
    """Single day of 1-minute OHLCV for one symbol."""
    rng = np.random.default_rng(42)
    n_rows = 1440
    price = 30000 + np.cumsum(rng.normal(0, 10, n_rows))
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n_rows, freq="1min"),
            "open": price,
            "high": price * 1.001,
            "low": price * 0.999,
            "close": price,
            "volume": np.abs(rng.normal(5000, 1000, n_rows)),
        }
    )


@pytest.fixture(scope="session")
def synthetic_daily_df():
    """Daily OHLCV for all 3 tickers across the full source split horizon."""
    rng = np.random.default_rng(0)
    base_dates = pd.date_range("2017-10-01", "2025-02-15", freq="D")
    base_prices = {"BTC": 30000.0, "ETH": 1800.0, "SOL": 120.0}
    vol_scales = {"BTC": 0.020, "ETH": 0.024, "SOL": 0.030}
    frames = []

    for ticker in TICKERS:
        shocks = rng.normal(0, vol_scales[ticker], len(base_dates))
        price = base_prices[ticker] * np.exp(np.cumsum(shocks))
        frames.append(
            pd.DataFrame(
                {
                    "date": base_dates.date,
                    "ticker": ticker,
                    "open": price * 0.998,
                    "high": price * 1.005,
                    "low": price * 0.995,
                    "close": price,
                    "volume": np.abs(rng.normal(5_000_000, 800_000, len(base_dates))),
                }
            )
        )

    return pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def split_dfs(split_module, synthetic_daily_df):
    """Chronological train/validation/test/hold splits built with the source splitter."""
    df = synthetic_daily_df.copy()
    train = split_module.split_by_date(df, split_module.TRAIN_START, split_module.TRAIN_END)
    val = split_module.split_by_date(df, split_module.VAL_START, split_module.VAL_END)
    test = split_module.split_by_date(df, split_module.TEST_START, split_module.TEST_END)
    hold = split_module.split_by_date(df, split_module.HOLD_START, split_module.HOLD_END)
    return train, val, test, hold


@pytest.fixture(scope="session")
def feature_df(feature_module, split_dfs):
    """Feature-engineered training split."""
    train, _, _, _ = split_dfs
    return feature_module.engineer_features_for_split(train.copy(), "train")


@pytest.fixture(scope="session")
def feature_splits(feature_module, split_dfs):
    """Feature-engineered train/validation/test/hold splits."""
    train, val, test, hold = split_dfs
    train_f = feature_module.engineer_features_for_split(train.copy(), "train")
    val_f = feature_module.engineer_features_for_split(val.copy(), "val")
    test_f = feature_module.engineer_features_for_split(test.copy(), "test")
    hold_f = feature_module.engineer_features_for_split(hold.copy(), "hold")
    return train_f, val_f, test_f, hold_f

