import numpy as np
import pandas as pd
import pytest

EXCLUDE_COLS = {"date", "ticker", "open", "high", "low", "close", "volume", "target_vol"}
pytestmark = pytest.mark.filterwarnings(
    "ignore:X does not have valid feature names, but LGBMRegressor was fitted with feature names:UserWarning"
)


def _feature_columns(df):
    return [col for col in df.columns if col not in EXCLUDE_COLS]


def _group_head(df, n_rows):
    return df.groupby("ticker", group_keys=False).head(n_rows).reset_index(drop=True)


def _small_model_splits(feature_splits):
    train, val, test, hold = feature_splits
    def latest_rows(df, n_rows):
        return df.groupby("ticker", group_keys=False).tail(n_rows).sort_values(["ticker", "date"]).reset_index(drop=True)
    return (
        latest_rows(train, 60),
        latest_rows(val, 30),
        latest_rows(test, 30),
        latest_rows(hold, 20),
    )


def _persistent_target_splits(feature_splits):
    def rewrite(df):
        out = df.copy()
        out["target_vol"] = (
            0.45 * out["rv_daily"].fillna(0)
            + 0.35 * out["rv_weekly"].fillna(out["rv_daily"].fillna(0))
            + 0.20 * out["rv_monthly"].fillna(out["rv_weekly"].fillna(0))
            + 1e-6
        )
        return out

    train, val, test, hold = _small_model_splits(feature_splits)
    return tuple(rewrite(df) for df in (train, val, test, hold))


@pytest.fixture(scope="module")
def model_splits(feature_splits):
    return _small_model_splits(feature_splits)


@pytest.fixture(scope="module")
def garch_output(model_module, model_splits):
    return model_module.train_garch_model(*model_splits)


@pytest.fixture(scope="module")
def lightgbm_output(model_module, model_splits):
    return model_module.train_lightgbm_model(*model_splits)


def test_feature_count(feature_df):
    assert len(_feature_columns(feature_df)) >= 25, "Crypto feature engineering should create at least 25 usable features."


def test_target_is_positive(feature_df):
    assert feature_df["target_vol"].dropna().ge(0).all(), "Crypto target_vol should be non-negative wherever it is defined."


def test_no_lookahead_bias(feature_df, split_dfs):
    train_raw, _, _, _ = split_dfs
    expected = train_raw.copy().sort_values(["ticker", "date"]).reset_index(drop=True)
    expected["log_return"] = expected.groupby("ticker")["close"].transform(lambda s: np.log(s / s.shift(1)))
    expected["expected_target"] = expected.groupby("ticker")["log_return"].shift(-1).abs()
    merged = feature_df.merge(expected[["date", "ticker", "expected_target"]], on=["date", "ticker"], how="left")
    assert np.allclose(merged["target_vol"], merged["expected_target"], equal_nan=False), "Crypto target_vol should equal the next-day absolute log return within each ticker."


def test_har_features_present(feature_df):
    required = {"rv_daily", "rv_weekly", "rv_monthly"}
    assert required.issubset(feature_df.columns), "Crypto HAR-V features should include daily, weekly, and monthly realized variance columns."


def test_calendar_features_present(feature_df):
    required = {"day_of_week", "month"}
    assert required.issubset(feature_df.columns), "Crypto calendar features should include day_of_week and month."


def test_lag_features_present(feature_df):
    required = {"vol_lag1", "vol_lag5", "vol_lag22"}
    assert required.issubset(feature_df.columns), "Crypto lag features should include 1-day, 5-day, and 22-day volatility lags."


def test_no_infinite_values(feature_df):
    numeric = feature_df.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.to_numpy()).any(), "Crypto feature columns should not contain infinite values."


def test_garch_returns_metrics_dict(garch_output):
    results, _ = garch_output
    assert {"rmse", "mae", "qlike"}.issubset(results["train"]), "Crypto GARCH training should return RMSE, MAE, and QLIKE metrics."


def test_harv_coefficients_positive(model_module, feature_splits, monkeypatch):
    captured = {}
    original_lr = model_module.LinearRegression

    class CapturingLinearRegression(original_lr):
        def fit(self, X, y):
            fitted = super().fit(X, y)
            captured["coef_"] = self.coef_.copy()
            return fitted

    monkeypatch.setattr(model_module, "LinearRegression", CapturingLinearRegression)
    model_module.train_harv_model(*_persistent_target_splits(feature_splits))
    assert np.all(captured["coef_"] > 0), "Crypto HAR-V coefficients should stay positive on persistent synthetic volatility data."


def test_lightgbm_predictions_nonneg(lightgbm_output):
    _, predictions, _ = lightgbm_output
    assert all(np.all(np.asarray(preds) >= 0) for preds in predictions.values()), "Crypto LightGBM predictions should be non-negative across all evaluated splits."


def test_qlike_loss_finite(model_module):
    qlike = model_module.qlike_loss(np.array([0.01, 0.02, 0.03]), np.array([0.011, 0.019, 0.031]))
    assert np.isfinite(qlike), "Crypto qlike_loss should return a finite scalar for valid positive inputs."


def test_evaluate_model_keys(model_module):
    metrics = model_module.evaluate_predictions(np.array([0.01, 0.02]), np.array([0.011, 0.019]), "test")
    assert {"rmse", "mae", "qlike"}.issubset(metrics), "Crypto evaluate_predictions should expose RMSE, MAE, and QLIKE metrics."
