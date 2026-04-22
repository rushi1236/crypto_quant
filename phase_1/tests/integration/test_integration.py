import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def _group_head(df, n_rows):
    return df.groupby("ticker", group_keys=False).head(n_rows).reset_index(drop=True)


def _group_tail(df, n_rows):
    return df.groupby("ticker", group_keys=False).tail(n_rows).sort_values(["ticker", "date"]).reset_index(drop=True)


def test_full_pipeline_runs_without_error(split_module, feature_module, model_module, backtesting_module, synthetic_daily_df):
    raw_df = synthetic_daily_df.copy()
    splits = (
        split_module.split_by_date(raw_df, split_module.TRAIN_START, split_module.TRAIN_END),
        split_module.split_by_date(raw_df, split_module.VAL_START, split_module.VAL_END),
        split_module.split_by_date(raw_df, split_module.TEST_START, split_module.TEST_END),
        split_module.split_by_date(raw_df, split_module.HOLD_START, split_module.HOLD_END),
    )
    assert len(splits) == 4 and all(not df.empty for df in splits), "Crypto split stage should return four non-empty DataFrames."

    train_f = feature_module.engineer_features_for_split(splits[0].copy(), "train")
    val_f = feature_module.engineer_features_for_split(splits[1].copy(), "val")
    test_f = feature_module.engineer_features_for_split(splits[2].copy(), "test")
    hold_f = feature_module.engineer_features_for_split(splits[3].copy(), "hold")
    feature_cols = [col for col in train_f.columns if col not in {"date", "ticker", "open", "high", "low", "close", "volume", "target_vol"}]
    assert len(feature_cols) >= 25 and not train_f[feature_cols].isna().all().any(), "Crypto feature engineering should create at least 25 features with no all-NaN feature columns."

    train_small = _group_tail(train_f, 60)
    val_small = _group_tail(val_f, 30)
    test_small = _group_tail(test_f, 30)
    hold_small = _group_tail(hold_f, 20)
    garch_results, _ = model_module.train_garch_model(train_small, val_small, test_small, hold_small)
    assert np.isfinite(garch_results["train"]["rmse"]), "Crypto GARCH training should produce a finite train RMSE."

    harv_results, _ = model_module.train_harv_model(train_small, val_small, test_small, hold_small)
    assert np.isfinite(harv_results["train"]["rmse"]), "Crypto HAR-V training should produce a finite train RMSE."

    lgb_results, _, _ = model_module.train_lightgbm_model(train_small, val_small, test_small, hold_small)
    assert np.isfinite(lgb_results["train"]["rmse"]), "Crypto LightGBM training should produce a finite train RMSE."

    feature_train = train_small[feature_cols]
    target_train = train_small["target_vol"]
    lightgbm_model = LGBMRegressor(n_estimators=50, learning_rate=0.05, max_depth=4, random_state=42, verbose=-1)
    lightgbm_model.fit(feature_train, target_train, callbacks=[])
    price_slice_dates = sorted(test_f["date"].unique())[:10]
    feature_slice = test_f[test_f["date"].isin(price_slice_dates)].copy()
    price_slice = splits[2][splits[2]["date"].isin(price_slice_dates)].copy()
    returns_dict = backtesting_module.calculate_returns(price_slice.assign(date=pd.to_datetime(price_slice["date"])))
    backtest_results = backtesting_module.run_backtest(
        backtesting_module.strategy_inverse_vol,
        "inverse_vol",
        "M",
        lightgbm_model,
        feature_cols,
        feature_slice.assign(date=pd.to_datetime(feature_slice["date"])),
        price_slice.assign(date=pd.to_datetime(price_slice["date"])),
        returns_dict,
    )
    history = backtest_results["history"]
    assert "portfolio_value" in history.columns and (history["portfolio_value"] > 0).all(), "Crypto backtesting should return a strictly positive portfolio_value series."

    assert np.isfinite(backtest_results["final_value"]) and backtest_results["final_value"] > 0, "Crypto full pipeline should finish with a positive finite final portfolio value."
