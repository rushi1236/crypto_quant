import numpy as np
import pandas as pd
import pytest


def _price_slice(split_dfs):
    _, _, test, _ = split_dfs
    dates = sorted(test["date"].unique())[:10]
    return test[test["date"].isin(dates)].copy()


def _prices_for_date(df, date):
    day_df = df[df["date"] == date]
    return dict(zip(day_df["ticker"], day_df["close"]))


def test_equal_weight_sums_to_one(backtesting_module):
    weights = backtesting_module.strategy_equal_weight(pd.Timestamp("2024-01-01"))
    assert abs(sum(weights.values()) - 1.0) <= 1e-9, "Crypto equal-weight strategy should allocate 100% of capital."


def test_inverse_vol_sums_to_one(backtesting_module):
    weights = backtesting_module.strategy_inverse_vol(pd.Timestamp("2024-01-01"), {"BTC": 0.02, "ETH": 0.03, "SOL": 0.04})
    assert abs(sum(weights.values()) - 1.0) <= 1e-9, "Crypto inverse-vol strategy should allocate 100% of capital."


def test_inverse_vol_low_vol_gets_more(backtesting_module):
    weights = backtesting_module.strategy_inverse_vol(pd.Timestamp("2024-01-01"), {"BTC": 0.02, "ETH": 0.03, "SOL": 0.06})
    assert weights["BTC"] > weights["ETH"] > weights["SOL"], "Crypto inverse-vol weighting should favor lower predicted volatility."


def test_momentum_filter_keeps_positive_sharpe_assets(backtesting_module):
    momentum = {
        "BTC": {"return": 0.10, "vol": 0.02, "sharpe": 1.5},
        "ETH": {"return": -0.05, "vol": 0.03, "sharpe": -0.4},
        "SOL": {"return": 0.03, "vol": 0.05, "sharpe": 0.1},
    }
    weights = backtesting_module.strategy_momentum_inverse_vol(
        pd.Timestamp("2024-01-01"),
        {"BTC": 0.02, "ETH": 0.03, "SOL": 0.04},
        momentum,
    )
    assert weights == {"BTC": 1.0, "ETH": 0.0, "SOL": 0.0}, "Crypto momentum strategy should keep only assets with positive return and Sharpe above the threshold."


def test_transaction_cost_applied(backtesting_module, split_dfs):
    price_slice = _price_slice(split_dfs)
    first_date = sorted(price_slice["date"].unique())[0]
    bt = backtesting_module.Backtest(backtesting_module.strategy_equal_weight, "equal_weight", "M")
    bt.rebalance(first_date, _prices_for_date(price_slice, first_date), backtesting_module.strategy_equal_weight(first_date))
    bt.update_daily(first_date, _prices_for_date(price_slice, first_date))
    assert bt.history[0]["portfolio_value"] < backtesting_module.INITIAL_CAPITAL, "Crypto transaction costs should reduce portfolio value immediately after the first rebalance."


def test_portfolio_value_starts_at_capital(backtesting_module, split_dfs):
    price_slice = _price_slice(split_dfs)
    first_date = sorted(price_slice["date"].unique())[0]
    bt = backtesting_module.Backtest(backtesting_module.strategy_equal_weight, "equal_weight", "M")
    bt.update_daily(first_date, _prices_for_date(price_slice, first_date))
    assert bt.history[0]["portfolio_value"] == backtesting_module.INITIAL_CAPITAL, "Crypto portfolio value should start at the configured initial capital before any trades."


def test_no_negative_portfolio_value(backtesting_module, split_dfs):
    price_slice = _price_slice(split_dfs)
    dates = sorted(price_slice["date"].unique())
    bt = backtesting_module.Backtest(backtesting_module.strategy_equal_weight, "equal_weight", "M")
    bt.rebalance(dates[0], _prices_for_date(price_slice, dates[0]), backtesting_module.strategy_equal_weight(dates[0]))
    for date in dates:
        bt.update_daily(date, _prices_for_date(price_slice, date))
    history = bt.get_results()["history"]
    assert (history["portfolio_value"] >= 0).all(), "Crypto portfolio value should never go negative during the simulation."


def test_btc_only_strategy_weight(backtesting_module):
    weights = backtesting_module.strategy_btc_only(pd.Timestamp("2024-01-01"))
    assert weights == {"BTC": 1.0, "ETH": 0.0, "SOL": 0.0}, "Crypto BTC-only strategy should allocate 100% to BTC and 0% elsewhere."


def test_cash_to_zero_on_full_investment(backtesting_module, split_dfs):
    price_slice = _price_slice(split_dfs)
    first_date = sorted(price_slice["date"].unique())[0]
    bt = backtesting_module.Backtest(backtesting_module.strategy_equal_weight, "equal_weight", "M")
    bt.rebalance(first_date, _prices_for_date(price_slice, first_date), backtesting_module.strategy_equal_weight(first_date))
    assert abs(bt.cash) <= 1e-9, "Crypto rebalancing should leave essentially no cash after a fully invested allocation."


def test_rebalance_records_trades(backtesting_module, split_dfs):
    price_slice = _price_slice(split_dfs)
    first_date = sorted(price_slice["date"].unique())[0]
    bt = backtesting_module.Backtest(backtesting_module.strategy_equal_weight, "equal_weight", "M")
    bt.rebalance(first_date, _prices_for_date(price_slice, first_date), backtesting_module.strategy_equal_weight(first_date))
    assert len(bt.trades) > 0, "Crypto rebalancing should record trades when target weights differ from current holdings."

