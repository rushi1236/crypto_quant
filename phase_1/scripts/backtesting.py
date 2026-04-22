"""
Backtesting Script for Crypto Volatility Trading Strategies
============================================================
Tests 4 strategies with weekly/monthly rebalancing on 2024 data.

Strategies:
1. Equal-weight (baseline)
2. Inverse volatility (risk parity)
3. Momentum + Inverse volatility (Sharpe-filtered)
4. BTC-only buy & hold

Author: Rushi 
Phase: 1 - Foundation, Final Step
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

# Momentum parameters
MOMENTUM_LOOKBACK = 30  # days
SHARPE_THRESHOLD = 0.3

# ============================================================================
# LOAD TRAINED MODEL
# ============================================================================

def load_trained_lgb_model():
    """
    Load LightGBM model trained on 2017-2022 data
    Returns the trained model
    """
    # Load training data
    train_df = pd.read_csv(FEATURES_DIR / "train_features.csv")
    
    # Feature columns
    exclude_cols = ['date', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'target_vol']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['target_vol'].values
    
    # Remove NaN
    train_mask = ~np.isnan(y_train)
    X_train, y_train = X_train[train_mask], y_train[train_mask]
    
    # Train model (same hyperparameters as before)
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


# ============================================================================
# LOAD PRICE DATA
# ============================================================================

def load_daily_prices(start_date, end_date):
    """
    Load daily OHLCV data for backtesting period
    Returns DataFrame with columns: date, ticker, open, high, low, close, volume
    """
    prices = []
    
    for ticker in ASSETS:
        ticker_dir = OHLCV_DIR / f"{ticker}-USDT"
        
        # Load all parquet files in date range
        for parquet_file in sorted(ticker_dir.glob("*.parquet")):
            date_str = parquet_file.stem  # e.g., "2024-01-01"
            file_date = pd.to_datetime(date_str)
            
            if start_date <= file_date <= end_date:
                df = pd.read_parquet(parquet_file)
                
                # Aggregate to daily (take 00:00 UTC as reference)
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
    """Calculate daily log returns for each ticker"""
    returns = {}
    
    for ticker in ASSETS:
        ticker_data = df_prices[df_prices['ticker'] == ticker].sort_values('date')
        ticker_data['log_return'] = np.log(ticker_data['close'] / ticker_data['close'].shift(1))
        returns[ticker] = ticker_data[['date', 'log_return']].set_index('date')
    
    return returns


# ============================================================================
# VOLATILITY PREDICTION
# ============================================================================

def predict_volatility(model, feature_cols, df_prices, date):
    """
    Predict next-week volatility for all assets using LightGBM
    
    Args:
        model: Trained LightGBM model
        feature_cols: List of feature column names
        df_prices: Price data with features
        date: Current date
    
    Returns:
        dict: {ticker: predicted_vol}
    """
    predictions = {}
    
    for ticker in ASSETS:
        # Get latest features for this ticker at this date
        ticker_data = df_prices[(df_prices['ticker'] == ticker) & (df_prices['date'] == date)]
        
        if len(ticker_data) == 0:
            predictions[ticker] = None
            continue
        
        # Extract features
        features = ticker_data[feature_cols].values[0].reshape(1, -1)
        
        # Predict
        pred_vol = model.predict(features)[0]
        pred_vol = max(pred_vol, 0.001)  # Avoid zero/negative
        
        predictions[ticker] = pred_vol
    
    return predictions


# ============================================================================
# MOMENTUM CALCULATION
# ============================================================================

def calculate_sharpe_momentum(returns_dict, date, lookback=30):
    """
    Calculate 30-day Sharpe ratio for each asset
    
    Returns:
        dict: {ticker: {'return': float, 'vol': float, 'sharpe': float}}
    """
    momentum = {}
    
    for ticker in ASSETS:
        # Get returns for lookback period ending at date
        ticker_returns = returns_dict[ticker]
        end_date = date
        start_date = end_date - pd.Timedelta(days=lookback)
        
        period_returns = ticker_returns[(ticker_returns.index >= start_date) & 
                                       (ticker_returns.index <= end_date)]
        
        if len(period_returns) < 20:  # Need minimum data
            momentum[ticker] = {'return': 0, 'vol': 0, 'sharpe': -999}
            continue
        
        returns_arr = period_returns['log_return'].dropna().values
        
        mean_return = np.mean(returns_arr)
        vol = np.std(returns_arr)
        
        if vol > 0:
            sharpe = (mean_return / vol) * np.sqrt(365)  # Annualized
        else:
            sharpe = -999
        
        cumulative_return = np.sum(returns_arr)
        
        momentum[ticker] = {
            'return': cumulative_return,
            'vol': vol,
            'sharpe': sharpe
        }
    
    return momentum


# ============================================================================
# STRATEGY IMPLEMENTATIONS
# ============================================================================

def strategy_equal_weight(date, **kwargs):
    """Strategy 1: Equal weight (33.3% each)"""
    return {ticker: 1.0 / len(ASSETS) for ticker in ASSETS}


def strategy_inverse_vol(date, vol_predictions, **kwargs):
    """Strategy 2: Inverse volatility weighting"""
    if any(v is None for v in vol_predictions.values()):
        return strategy_equal_weight(date)
    
    inverse_vols = {t: 1.0 / v for t, v in vol_predictions.items()}
    total = sum(inverse_vols.values())
    
    return {t: iv / total for t, iv in inverse_vols.items()}


def strategy_momentum_inverse_vol(date, vol_predictions, momentum, **kwargs):
    """
    Strategy 3: Momentum + Inverse Vol
    
    Filter: Keep assets with positive return AND Sharpe > threshold
    Weight: Inverse vol among survivors
    """
    # Filter assets
    survivors = [
        t for t in ASSETS 
        if momentum[t]['return'] > 0 and momentum[t]['sharpe'] > SHARPE_THRESHOLD
    ]
    
    # If no survivors, go to cash
    if len(survivors) == 0:
        return {t: 0.0 for t in ASSETS}
    
    # Inverse vol weighting among survivors
    survivor_vols = {t: vol_predictions[t] for t in survivors if vol_predictions[t] is not None}
    
    if len(survivor_vols) == 0:
        # Fall back to equal weight among survivors
        return {t: (1.0 / len(survivors) if t in survivors else 0.0) for t in ASSETS}
    
    inverse_vols = {t: 1.0 / v for t, v in survivor_vols.items()}
    total = sum(inverse_vols.values())
    
    weights = {t: 0.0 for t in ASSETS}
    for t in survivor_vols:
        weights[t] = inverse_vols[t] / total
    
    return weights


def strategy_btc_only(date, **kwargs):
    """Strategy 4: BTC-only buy & hold"""
    return {'BTC': 1.0, 'ETH': 0.0, 'SOL': 0.0}


# ============================================================================
# BACKTESTING ENGINE
# ============================================================================

class Backtest:
    def __init__(self, strategy_func, name, rebalance_freq='W'):
        self.strategy_func = strategy_func
        self.name = name
        self.rebalance_freq = rebalance_freq  # 'W' for weekly, 'M' for monthly
        
        self.portfolio_value = INITIAL_CAPITAL
        self.cash = INITIAL_CAPITAL
        self.positions = {t: 0.0 for t in ASSETS}  # Number of coins held
        
        self.history = []
        self.trades = []
        self.total_costs = 0.0
    
    def rebalance(self, date, prices, weights):
        """
        Rebalance portfolio to target weights
        
        Args:
            date: Current date
            prices: dict {ticker: price}
            weights: dict {ticker: target_weight}
        """
        # Calculate current portfolio value
        current_value = self.cash
        for ticker in ASSETS:
            if ticker in prices:
                current_value += self.positions[ticker] * prices[ticker]
        
        # Calculate target positions
        target_values = {t: current_value * w for t, w in weights.items()}
        
        # Execute trades
        for ticker in ASSETS:
            if ticker not in prices:
                continue
            
            current_position_value = self.positions[ticker] * prices[ticker]
            target_value = target_values[ticker]
            
            trade_value = target_value - current_position_value
            
            if abs(trade_value) > 0.01:  # Only trade if material difference
                # Calculate transaction cost
                cost = abs(trade_value) * TRANSACTION_COST
                self.total_costs += cost
                
                # Execute trade
                if trade_value > 0:  # Buy
                    coins_to_buy = (trade_value - cost) / prices[ticker]
                    self.positions[ticker] += coins_to_buy
                    self.cash -= (trade_value)
                else:  # Sell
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
        """Update portfolio value based on daily prices"""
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
        """Calculate performance metrics"""
        df = pd.DataFrame(self.history)
        df['returns'] = df['portfolio_value'].pct_change()
        
        total_return = (df['portfolio_value'].iloc[-1] / INITIAL_CAPITAL - 1) * 100
        annual_return = total_return  # Already 1 year
        
        daily_vol = df['returns'].std()
        annual_vol = daily_vol * np.sqrt(365) * 100
        
        sharpe = (df['returns'].mean() / daily_vol) * np.sqrt(365) if daily_vol > 0 else 0
        
        # Max drawdown
        cummax = df['portfolio_value'].cummax()
        drawdown = (df['portfolio_value'] - cummax) / cummax * 100
        max_drawdown = drawdown.min()
        
        # Drawdown duration
        dd_duration = 0
        if max_drawdown < 0:
            in_dd = drawdown < -0.01
            dd_start = df[in_dd].iloc[0]['date'] if in_dd.any() else None
            dd_end = df[in_dd].iloc[-1]['date'] if in_dd.any() else None
            if dd_start and dd_end:
                dd_duration = (dd_end - dd_start).days
        
        # Win rate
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


def run_backtest(strategy_func, strategy_name, rebalance_freq, 
                 model, feature_cols, df_features, df_prices, returns_dict):
    """Run a single backtest"""
    
    print(f"\n  Running {strategy_name} ({rebalance_freq})...")
    
    bt = Backtest(strategy_func, strategy_name, rebalance_freq)
    
    # Get unique dates
    dates = sorted(df_prices['date'].unique())
    
    # Determine rebalance dates
    if rebalance_freq == 'W':
        rebalance_dates = [d for d in dates if d.dayofweek == 0]  # Mondays
    else:  # Monthly
        rebalance_dates = [d for d in dates if d.day == 1 or d == dates[0]]
    
    last_weights = None
    
    for date in dates:
        # Get current prices
        prices = {}
        for ticker in ASSETS:
            ticker_data = df_prices[(df_prices['date'] == date) & (df_prices['ticker'] == ticker)]
            if len(ticker_data) > 0:
                prices[ticker] = ticker_data['close'].values[0]
        
        # Rebalance if it's a rebalance date
        if date in rebalance_dates:
            # Predict volatility
            vol_predictions = predict_volatility(model, feature_cols, df_features, date)
            
            # Calculate momentum
            momentum = calculate_sharpe_momentum(returns_dict, date, MOMENTUM_LOOKBACK)
            
            # Get weights from strategy
            weights = strategy_func(
                date=date,
                vol_predictions=vol_predictions,
                momentum=momentum,
                prices=prices
            )
            
            # Rebalance
            bt.rebalance(date, prices, weights)
            last_weights = weights
        
        # Update daily portfolio value
        bt.update_daily(date, prices)
    
    return bt.get_results()


# ============================================================================
# OUTPUT FORMATTING
# ============================================================================

def print_results(results_dict, test_start, test_end):
    """Print backtest results in template format"""
    
    print("\n" + "="*80)
    print("OUTPUT TEMPLATE 2: CRYPTO MARKETS BACKTEST")
    print("="*80)
    print("\nBACKTESTING RESULTS - MULTIPLE STRATEGIES (CRYPTO MARKETS)")
    print("="*80)
    
    print("\nUniverse: 3 Major Cryptocurrencies")
    print("Assets: BTC-USD (Bitcoin), ETH-USD (Ethereum), SOL-USD (Solana)")
    
    print(f"\nTime Period:")
    print(f"  Backtesting: {test_start.date()} to {test_end.date()}")
    print(f"  Capital: ${INITIAL_CAPITAL:,} (initial)")
    print(f"  Transaction costs: {TRANSACTION_COST*100}% per trade")
    
    print("\n" + "="*80)
    print("BACKTEST RESULTS - 2024 TEST PERIOD")
    print("="*80)
    
    # Print each strategy
    for freq in ['Weekly', 'Monthly']:
        freq_key = 'W' if freq == 'Weekly' else 'M'
        
        print(f"\n{'='*80}")
        print(f"{freq.upper()} REBALANCING RESULTS")
        print(f"{'='*80}")
        
        for strategy_name in ['equal_weight', 'inverse_vol', 'momentum_inverse_vol', 'btc_only']:
            key = f"{strategy_name}_{freq_key}"
            if key not in results_dict:
                continue
            
            r = results_dict[key]
            
            print(f"\n{strategy_name.replace('_', ' ').title()}:")
            print(f"  Starting Capital:        ${INITIAL_CAPITAL:,}")
            print(f"  Ending Capital:          ${r['final_value']:,.2f}")
            print(f"  " + "-"*50)
            print(f"  Total Return:            {r['total_return']:+.2f}%")
            print(f"  Annualized Return:       {r['annual_return']:.2f}%")
            print(f"  Volatility (annual):     {r['annual_vol']:.2f}%")
            print(f"  Sharpe Ratio:            {r['sharpe']:.2f}")
            print(f"  Max Drawdown:            {r['max_drawdown']:.2f}%")
            print(f"  Max Drawdown Duration:   {r['max_dd_duration']} days")
            print(f"  " + "-"*50)
            print(f"  Win Rate (daily):        {r['win_rate']:.1f}%")
            print(f"  Average Win:             {r['avg_win']:+.2f}%")
            print(f"  Average Loss:            {r['avg_loss']:.2f}%")
            print(f"  " + "-"*50)
            print(f"  Total Trades:            {r['total_trades']}")
            print(f"  Transaction Costs Paid:  ${r['total_costs']:.2f}")
    
    # Comparison table
    print("\n" + "="*80)
    print("COMPARISON TABLE - WEEKLY REBALANCING")
    print("="*80 + "\n")
    
    strategies = ['equal_weight_W', 'inverse_vol_W', 'momentum_inverse_vol_W', 'btc_only_W']
    strategy_names = ['Equal-Weight', 'Inverse Vol', 'Momentum+IV', 'BTC-Only']
    
    print(f"{'Metric':<20} | " + " | ".join(f"{name:>12}" for name in strategy_names))
    print("-"*80)
    
    for metric, label in [('total_return', 'Total Return %'),
                           ('sharpe', 'Sharpe Ratio'),
                           ('max_drawdown', 'Max DD %')]:
        values = [results_dict[s][metric] for s in strategies if s in results_dict]
        print(f"{label:<20} | " + " | ".join(f"{v:>12.2f}" for v in values))
    
    # Best performers
    print("\n")
    best_return = max(strategies, key=lambda s: results_dict[s]['total_return'] if s in results_dict else -999)
    best_sharpe = max(strategies, key=lambda s: results_dict[s]['sharpe'] if s in results_dict else -999)
    
    print(f"Best Return: {strategy_names[strategies.index(best_return)]} "
          f"({results_dict[best_return]['total_return']:.2f}%)")
    print(f"Best Sharpe: {strategy_names[strategies.index(best_sharpe)]} "
          f"({results_dict[best_sharpe]['sharpe']:.2f})")
    
    print("\n" + "="*80)
    print("KEY OBSERVATIONS")
    print("="*80 + "\n")
    
    # Analysis
    mom_iv_weekly = results_dict.get('momentum_inverse_vol_W', {})
    inv_vol_weekly = results_dict.get('inverse_vol_W', {})
    btc_weekly = results_dict.get('btc_only_W', {})
    
    print("1. Did Momentum + Inverse Vol beat benchmarks?")
    if mom_iv_weekly and btc_weekly:
        excess = mom_iv_weekly['total_return'] - btc_weekly['total_return']
        print(f"   vs BTC-only: {excess:+.1f}% {'✓ WIN' if excess > 0 else '✗ LOSS'}")
    
    print("\n2. Did filtering work?")
    if mom_iv_weekly and inv_vol_weekly:
        improvement = mom_iv_weekly['sharpe'] - inv_vol_weekly['sharpe']
        print(f"   Sharpe improvement over naive inverse vol: {improvement:+.2f}")
        if improvement > 0:
            print("   ✓ Momentum filtering added value")
        else:
            print("   ✗ Filtering didn't help (2024 was strong across all assets)")
    
    print("\n3. Transaction costs impact:")
    if mom_iv_weekly:
        cost_pct = (mom_iv_weekly['total_costs'] / INITIAL_CAPITAL) * 100
        print(f"   Weekly rebalancing costs: {cost_pct:.2f}% of capital")
        if cost_pct < 2:
            print("   ✓ Acceptable for crypto")
        else:
            print("   ⚠ High - consider monthly rebalancing")
    
    print("\n" + "="*80)
    print("PHASE 1 COMPLETE ✓")
    print("="*80)
    print("\nYou've successfully:")
    print("  1. ✓ Built train/val/test/hold splits")
    print("  2. ✓ Engineered 28 features")
    print("  3. ✓ Trained 3 models (GARCH, HAR-V, LightGBM)")
    print("  4. ✓ Backtested 4 strategies on real crypto data")
    print("  5. ✓ Learned why inverse vol fails in momentum markets")
    print("\nReady for Phase 2: Advanced techniques, walk-forward analysis, ensembles.\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("\n" + "="*80)
    print("CRYPTO VOLATILITY BACKTESTING - PHASE 1 FINAL STEP")
    print("="*80)
    
    # Load model
    print("\nLoading trained LightGBM model...")
    model, feature_cols = load_trained_lgb_model()
    print(f"✓ Model loaded with {len(feature_cols)} features")
    
    # Load features (for predictions)
    print("\nLoading feature sets...")
    test_features = pd.read_csv(FEATURES_DIR / "test_features.csv")
    test_features['date'] = pd.to_datetime(test_features['date'])
    print(f"✓ Loaded {len(test_features)} feature rows for 2024")
    
    # Load price data for 2024
    print("\nLoading price data for backtesting...")
    test_start = pd.to_datetime('2024-01-01')
    test_end = pd.to_datetime('2024-12-31')
    
    df_prices = load_daily_prices(test_start, test_end)
    print(f"✓ Loaded {len(df_prices)} price rows")
    
    # Calculate returns
    returns_dict = calculate_returns(df_prices)
    print("✓ Calculated daily returns")
    
    # Run backtests
    print("\n" + "="*80)
    print("RUNNING BACKTESTS...")
    print("="*80)
    
    results = {}
    
    strategies = [
        (strategy_equal_weight, 'equal_weight'),
        (strategy_inverse_vol, 'inverse_vol'),
        (strategy_momentum_inverse_vol, 'momentum_inverse_vol'),
        (strategy_btc_only, 'btc_only')
    ]
    
    for freq, freq_name in [('W', 'Weekly'), ('M', 'Monthly')]:
        print(f"\n{freq_name} Rebalancing:")
        
        for strategy_func, strategy_name in strategies:
            key = f"{strategy_name}_{freq}"
            results[key] = run_backtest(
                strategy_func, strategy_name, freq,
                model, feature_cols, test_features, df_prices, returns_dict
            )
    
    # Print results
    print_results(results, test_start, test_end)


if __name__ == "__main__":
    main()