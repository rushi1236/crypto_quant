import pytest
import pandas as pd
import numpy as np

from scripts.engineer_features import calculate_single_asset_features


def test_single_asset_features_add_columns():
    """Basic sanity test: features are added and no crash occurs."""

    # Minimal synthetic OHLCV data (30 days)
    dates = pd.date_range("2022-01-01", periods=30, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "open": np.random.rand(30) * 100,
        "high": np.random.rand(30) * 110,
        "low": np.random.rand(30) * 90,
        "close": np.random.rand(30) * 100,
        "volume": np.random.rand(30) * 1_000,
        "num_candles": np.ones(30),
    })

    out = calculate_single_asset_features(df, ticker="BTC-USDT")

    # Assertions (this is what matters)
    assert len(out) == len(df)
    assert "ticker" in out.columns
    assert out["ticker"].iloc[0] == "BTC-USDT"

    # Feature existence (spot check, not everything)
    expected_features = [
        "realized_vol_20d",
        "momentum_20d",
        "volume_normalized",
    ]

    for col in expected_features:
        assert col in out.columns, f"Missing feature: {col}"