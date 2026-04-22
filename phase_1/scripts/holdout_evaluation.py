"""
Holdout Evaluation for Crypto Volatility Trading Strategies
============================================================
TRUE BLIND TEST on 2025 data (Jan 1 - Sep 30, 2025)

This is a ONE-TIME evaluation. Do not iterate after seeing results.

Author: Rushi 
Phase: 1 - Foundation, Final Validation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
import lightgbm as lgb

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
FEATURES_DIR = DATA_DIR / "features"
OHLCV_DIR = DATA_DIR / "ohlcv"

INITIAL_CAPITAL = 10000
TRANSACTION_COST = 0.001  # 0.1%
ASSETS = ['BTC', 'ETH', 'SOL']

# Momentum parameters (same as 2024)
MOMENTUM_LOOKBACK = 30
SHARPE_THRESHOLD = 0.3

# ============================================================================
# LOAD UTILITIES FROM BACKTESTING
# ============================================================================

def load_trained_lgb_model():
    """Load LightGBM model trained on 2017-2022 data"""
    train_df = pd.read_csv(FEATURES_DIR / "train_features.csv")
    
    exclude_cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'target_vol']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['target_vol'].values
    
    train_mask = ~np.isnan(y_train)
    X_train, y_train = X_train[train_mask], y_train[train_mask]
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'n_estimators': 500,
        'max_depth': 5,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'verbose': -1
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train, callbacks=[lgb.log_evaluation(0)])
    
    return model, feature_cols


def load_daily_prices(start_date, end_date):
    """Load daily OHLCV data"""
    prices = []
    
    for ticker in ASSETS:
        ticker_dir = OHLCV_DIR / f"{ticker}-USDT"
        
        for parquet_file in sorted(ticker_dir.glob("*.parquet")):
            date_str = parquet_file.stem
            file_date = pd.to_datetime(date_str)
            
            if start_date <= file_date <= end_date:
                df = pd.read_parquet(parquet_file)
                
                daily_ohlcv = {
                    'date': file_date,
                    'ticker': ticker,
                    'open': df['open'].iloc[0],
                    'high': df['high'].max(),
                    'low': df['low'].min(),
                    'close': df['close'].iloc[-1],
                    'volume': df['volume'].sum()
                }
                prices.append(daily_ohlcv)
    
    df_prices = pd.DataFrame(prices)
    df_prices = df_prices.sort_values(['date', 'ticker']).reset_index(drop=True)
    
    return df_prices


def calculate_returns(df_prices):
    """Calculate daily log returns"""
    returns = {}
    
    for ticker in ASSETS:
        ticker_data = df_prices[df_prices['ticker'] == ticker].sort_values('date')
        ticker_data['log_return'] = np.log(ticker_data['close'] / ticker_data['close'].shift(1))
        returns[ticker] = ticker_data[['date', 'log_return']].set_index('date')
    
    return returns


def predict_volatility(model, feature_cols, df_features, date):
    """Predict next-week volatility"""
    predictions = {}
    
    for ticker in ASSETS:
        ticker_data = df_features[(df_features['ticker'] == ticker) & (df_features['date'] == date)]
        
        if len(ticker_data) == 0:
            predictions[ticker] = None
            continue
        
        features = ticker_data[feature_cols].values[0].reshape(1, -1)
        pred_vol = model.predict(features)[0]
        pred_vol = max(pred_vol, 0.001)
        
        predictions[ticker] = pred_vol
    
    return predictions


def calculate_sharpe_momentum(returns_dict, date, lookback=30):
    """Calculate 30-day Sharpe momentum"""
    momentum = {}
    
    for ticker in ASSETS:
        ticker_returns = returns_dict[ticker]
        end_date = date
        start_date = end_date - pd.Timedelta(days=lookback)
        
        period_returns = ticker_returns[(ticker_returns.index >= start_date) & 
                                       (ticker_returns.index <= end_date)]
        
        if len(period_returns) < 20:
            momentum[ticker] = {'return': 0, 'vol': 0, 'sharpe': -999}
            continue
        
        returns_arr = period_returns['log_return'].dropna().values
        
        mean_return = np.mean(returns_arr)
        vol = np.std(returns_arr)
        
        if vol > 0:
            sharpe = (mean_return / vol) * np.sqrt(365)
        else:
            sharpe = -999
        
        cumulative_return = np.sum(returns_arr)
        
        momentum[ticker] = {
            'return': cumulative_return,
            'vol': vol,
            'sharpe': sharpe
        }
    
    return momentum


# Strategy functions (same as backtesting.py)
def strategy_equal_weight(date, **kwargs):
    return {ticker: 1.0 / len(ASSETS) for ticker in ASSETS}


def strategy_inverse_vol(date, vol_predictions, **kwargs):
    if any(v is None for v in vol_predictions.values()):
        return strategy_equal_weight(date)
    
    inverse_vols = {t: 1.0 / v for t, v in vol_predictions.items()}
    total = sum(inverse_vols.values())
    
    return {t: iv / total for t, iv in inverse_vols.items()}


def strategy_momentum_inverse_vol(date, vol_predictions, momentum, **kwargs):
    survivors = [
        t for t in ASSETS 
        if momentum[t]['return'] > 0 and momentum[t]['sharpe'] > SHARPE_THRESHOLD
    ]
    
    if len(survivors) == 0:
        return {t: 0.0 for t in ASSETS}
    
    survivor_vols = {t: vol_predictions[t] for t in survivors if vol_predictions[t] is not None}
    
    if len(survivor_vols) == 0:
        return {t: (1.0 / len(survivors) if t in survivors else 0.0) for t in ASSETS}
    
    inverse_vols = {t: 1.0 / v for t, v in survivor_vols.items()}
    total = sum(inverse_vols.values())
    
    weights = {t: 0.0 for t in ASSETS}
    for t in survivor_vols:
        weights[t] = inverse_vols[t] / total
    
    return weights


def strategy_btc_only(date, **kwargs):
    return {'BTC': 1.0, 'ETH': 0.0, 'SOL': 0.0}


# Backtest class (same as backtesting.py)
class Backtest:
    def __init__(self, strategy_func, name):
        self.strategy_func = strategy_func
        self.name = name
        
        self.portfolio_value = INITIAL_CAPITAL
        self.cash = INITIAL_CAPITAL
        self.positions = {t: 0.0 for t in ASSETS}
        
        self.history = []
        self.trades = []
        self.total_costs = 0.0
    
    def rebalance(self, date, prices, weights):
        current_value = self.cash
        for ticker in ASSETS:
            if ticker in prices:
                current_value += self.positions[ticker] * prices[ticker]
        
        target_values = {t: current_value * w for t, w in weights.items()}
        
        for ticker in ASSETS:
            if ticker not in prices:
                continue
            
            current_position_value = self.positions[ticker] * prices[ticker]
            target_value = target_values[ticker]
            
            trade_value = target_value - current_position_value
            
            if abs(trade_value) > 0.01:
                cost = abs(trade_value) * TRANSACTION_COST
                self.total_costs += cost
                
                if trade_value > 0:
                    coins_to_buy = (trade_value - cost) / prices[ticker]
                    self.positions[ticker] += coins_to_buy
                    self.cash -= trade_value
                else:
                    coins_to_sell = abs(trade_value) / prices[ticker]
                    self.positions[ticker] -= coins_to_sell
                    self.cash += (abs(trade_value) - cost)
                
                self.trades.append({
                    'date': date,
                    'ticker': ticker,
                    'trade_value': trade_value,
                    'cost': cost
                })
    
    def update_daily(self, date, prices):
        portfolio_value = self.cash
        
        positions_value = {}
        for ticker in ASSETS:
            if ticker in prices:
                value = self.positions[ticker] * prices[ticker]
                portfolio_value += value
                positions_value[ticker] = value
            else:
                positions_value[ticker] = 0
        
        self.history.append({
            'date': date,
            'portfolio_value': portfolio_value,
            'cash': self.cash,
            **positions_value
        })
    
    def get_results(self):
        df = pd.DataFrame(self.history)
        df['returns'] = df['portfolio_value'].pct_change()
        
        total_return = (df['portfolio_value'].iloc[-1] / INITIAL_CAPITAL - 1) * 100
        
        # Annualize for partial year
        days = len(df) - 1
        annual_return = ((df['portfolio_value'].iloc[-1] / INITIAL_CAPITAL) ** (365 / days) - 1) * 100
        
        daily_vol = df['returns'].std()
        annual_vol = daily_vol * np.sqrt(365) * 100
        
        sharpe = (df['returns'].mean() / daily_vol) * np.sqrt(365) if daily_vol > 0 else 0
        
        cummax = df['portfolio_value'].cummax()
        drawdown = (df['portfolio_value'] - cummax) / cummax * 100
        max_drawdown = drawdown.min()
        
        dd_duration = 0
        if max_drawdown < 0:
            in_dd = drawdown < -0.01
            if in_dd.any():
                dd_start = df[in_dd].iloc[0]['date']
                dd_end = df[in_dd].iloc[-1]['date']
                dd_duration = (dd_end - dd_start).days
        
        winning_days = (df['returns'] > 0).sum()
        total_days = len(df) - 1
        win_rate = (winning_days / total_days * 100) if total_days > 0 else 0
        
        avg_win = df[df['returns'] > 0]['returns'].mean() * 100 if (df['returns'] > 0).any() else 0
        avg_loss = df[df['returns'] < 0]['returns'].mean() * 100 if (df['returns'] < 0).any() else 0
        
        return {
            'final_value': df['portfolio_value'].iloc[-1],
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_vol': annual_vol,
            'sharpe': sharpe,
            'max_drawdown': max_drawdown,
            'max_dd_duration': dd_duration,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'total_trades': len(self.trades),
            'total_costs': self.total_costs,
            'history': df
        }


def run_holdout_backtest(strategy_func, strategy_name, model, feature_cols, 
                         df_features, df_prices, returns_dict):
    """Run backtest on 2025 holdout"""
    
    bt = Backtest(strategy_func, strategy_name)
    
    dates = sorted(df_prices['date'].unique())
    
    # Monthly rebalancing (1st of month)
    rebalance_dates = [d for d in dates if d.day == 1 or d == dates[0]]
    
    for date in dates:
        prices = {}
        for ticker in ASSETS:
            ticker_data = df_prices[(df_prices['date'] == date) & (df_prices['ticker'] == ticker)]
            if len(ticker_data) > 0:
                prices[ticker] = ticker_data['close'].values[0]
        
        if date in rebalance_dates:
            vol_predictions = predict_volatility(model, feature_cols, df_features, date)
            momentum = calculate_sharpe_momentum(returns_dict, date, MOMENTUM_LOOKBACK)
            
            weights = strategy_func(
                date=date,
                vol_predictions=vol_predictions,
                momentum=momentum,
                prices=prices
            )
            
            bt.rebalance(date, prices, weights)
        
        bt.update_daily(date, prices)
    
    return bt.get_results()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("HOLDOUT EVALUATION - 2025 CRYPTO MARKETS (TRUE OUT-OF-SAMPLE)")
    print("="*80)
    
    print("\n⚠️  CRITICAL WARNING ⚠️")
    print("This is a ONE-TIME evaluation. Do not iterate on strategy after seeing results.")
    print("Treat 2025 as if it were real money you deployed in January 2025.")
    
    # Load model
    print("\nLoading trained model...")
    model, feature_cols = load_trained_lgb_model()
    print(f"✓ Model loaded")
    
    # Load 2025 data
    print("\nLoading 2025 holdout data...")
    hold_start = pd.to_datetime('2025-01-01')
    hold_end = pd.to_datetime('2025-09-30')
    
    df_prices_2025 = load_daily_prices(hold_start, hold_end)
    print(f"✓ Loaded {len(df_prices_2025)} price rows ({len(df_prices_2025['date'].unique())} days)")
    
    hold_features = pd.read_csv(FEATURES_DIR / "hold_features.csv")
    hold_features['date'] = pd.to_datetime(hold_features['date'])
    print(f"✓ Loaded features")
    
    returns_dict_2025 = calculate_returns(df_prices_2025)
    print("✓ Calculated returns")
    
    # Calculate buy-and-hold returns for context
    print("\n" + "="*80)
    print("MARKET CONTEXT: 2025 ENVIRONMENT (Jan 1 - Sep 30)")
    print("="*80 + "\n")
    
    print("Asset Performance (Buy & Hold):")
    
    bh_returns = {}
    for ticker in ASSETS:
        ticker_prices = df_prices_2025[df_prices_2025['ticker'] == ticker].sort_values('date')
        if len(ticker_prices) > 0:
            start_price = ticker_prices['close'].iloc[0]
            end_price = ticker_prices['close'].iloc[-1]
            ret = ((end_price / start_price) - 1) * 100
            bh_returns[ticker] = ret
            
            # Calculate max drawdown
            prices = ticker_prices.set_index('date')['close']
            cummax = prices.cummax()
            dd = ((prices - cummax) / cummax * 100).min()
            
            print(f"  {ticker:3s}: {ret:+7.2f}% (max drawdown: {dd:.2f}%)")
    
    # Classify regime
    avg_return = np.mean(list(bh_returns.values()))
    if avg_return > 30:
        regime = "STRONG BULL MARKET"
    elif avg_return > 10:
        regime = "BULL MARKET"
    elif avg_return > -10:
        regime = "SIDEWAYS / CHOPPY"
    elif avg_return > -30:
        regime = "BEAR MARKET"
    else:
        regime = "SEVERE BEAR MARKET"
    
    print(f"\nMarket Regime Classification: {regime}")
    print(f"Average asset return: {avg_return:+.2f}%")
    
    # Run strategies
    print("\n" + "="*80)
    print("RUNNING 2025 HOLDOUT BACKTESTS (Monthly Rebalancing)")
    print("="*80)
    
    strategies = [
        (strategy_inverse_vol, 'Inverse-Vol'),
        (strategy_momentum_inverse_vol, 'Momentum+IV'),
        (strategy_equal_weight, 'Equal-Weight'),
        (strategy_btc_only, 'BTC-Only')
    ]
    
    results_2025 = {}
    
    for strategy_func, strategy_name in strategies:
        print(f"\n  Running {strategy_name}...")
        results_2025[strategy_name] = run_holdout_backtest(
            strategy_func, strategy_name,
            model, feature_cols, hold_features, df_prices_2025, returns_dict_2025
        )
    
    # Print results
    print("\n" + "="*80)
    print("2025 HOLDOUT RESULTS")
    print("="*80)
    
    for name in ['Inverse-Vol', 'Momentum+IV', 'Equal-Weight', 'BTC-Only']:
        r = results_2025[name]
        print(f"\n{name}:")
        print(f"  Final Value:       ${r['final_value']:,.2f}")
        print(f"  Total Return:      {r['total_return']:+.2f}%")
        print(f"  Annualized:        {r['annual_return']:+.2f}%")
        print(f"  Sharpe Ratio:      {r['sharpe']:.2f}")
        print(f"  Max Drawdown:      {r['max_drawdown']:.2f}%")
        print(f"  Win Rate:          {r['win_rate']:.1f}%")
        print(f"  Total Trades:      {r['total_trades']}")
        print(f"  Transaction Costs: ${r['total_costs']:.2f}")
    
    # Load 2024 results for comparison
    print("\n" + "="*80)
    print("COMPARISON: 2024 TEST vs 2025 HOLDOUT")
    print("="*80 + "\n")
    
    # 2024 results (from previous backtest - hardcoded for comparison)
    results_2024 = {
        'Inverse-Vol': {'total_return': 84.51, 'sharpe': 1.43, 'max_drawdown': -31.44},
        'Momentum+IV': {'total_return': -0.66, 'sharpe': 0.20, 'max_drawdown': -44.57},
        'Equal-Weight': {'total_return': 83.47, 'sharpe': 1.38, 'max_drawdown': -32.11},
        'BTC-Only': {'total_return': 118.02, 'sharpe': 1.84, 'max_drawdown': -26.30}
    }
    
    print(f"{'Strategy':<15} | {'2024 (Bull)':<12} | {'2025 (Hold)':<12} | {'Change':<12}")
    print("-" * 65)
    
    for name in ['Inverse-Vol', 'Momentum+IV', 'Equal-Weight', 'BTC-Only']:
        ret_2024 = results_2024[name]['total_return']
        ret_2025 = results_2025[name]['total_return']
        change = ret_2025 - ret_2024
        
        print(f"{name:<15} | {ret_2024:>+10.2f}% | {ret_2025:>+10.2f}% | {change:>+10.2f}%")
    
    # Key observations
    print("\n" + "="*80)
    print("KEY OBSERVATIONS")
    print("="*80 + "\n")
    
    print("1. Best Strategy in 2025:")
    best_2025 = max(results_2025.items(), key=lambda x: x[1]['total_return'])
    print(f"   {best_2025[0]} with {best_2025[1]['total_return']:+.2f}% return")
    
    print("\n2. Did Momentum+IV Work Better in 2025?")
    mom_2024 = results_2024['Momentum+IV']['total_return']
    mom_2025 = results_2025['Momentum+IV']['total_return']
    improvement = mom_2025 - mom_2024
    print(f"   2024: {mom_2024:+.2f}% | 2025: {mom_2025:+.2f}% | Change: {improvement:+.2f}%")
    if improvement > 20:
        print("   ✓ Significant improvement - momentum filtering helped in 2025")
    elif improvement > 0:
        print("   ~ Modest improvement - marginal benefit")
    else:
        print("   ✗ No improvement - strategy still struggled")
    
    print("\n3. Inverse-Vol Defensive Value:")
    inv_2025 = results_2025['Inverse-Vol']['total_return']
    eq_2025 = results_2025['Equal-Weight']['total_return']
    defense = inv_2025 - eq_2025
    print(f"   Inverse-Vol vs Equal-Weight: {defense:+.2f}%")
    if defense > 5:
        print("   ✓ Provided meaningful downside protection")
    elif defense > 0:
        print("   ~ Slight benefit")
    else:
        print("   ✗ Did not provide protection")
    
    print("\n4. BTC Dominance:")
    btc_2025 = results_2025['BTC-Only']['total_return']
    print(f"   BTC-only: {btc_2025:+.2f}%")
    if btc_2025 > best_2025[1]['total_return']:
        print("   ✓ BTC-only beat all strategies (again)")
    else:
        print("   ✗ Active strategy finally beat BTC-only!")
    
    print("\n" + "="*80)
    print("PHASE 1 COMPLETE ✓")
    print("="*80)
    print("\nYou've successfully completed:")
    print("  1. ✓ Train/val/test/hold splits (2017-2025)")
    print("  2. ✓ 28 features engineered")
    print("  3. ✓ 3 models trained (GARCH, HAR-V, LightGBM)")
    print("  4. ✓ Backtested on 2024 (bull market)")
    print("  5. ✓ Validated on 2025 holdout (true out-of-sample)")
    print("\nReady for Phase 2: Walk-forward analysis, regime detection, ensembles.\n")


if __name__ == "__main__":
    main()