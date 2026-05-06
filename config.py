"""
System Configuration
"""
from pathlib import Path

# Data paths
TDX_DATA_ROOT = Path(r"D:\tdx\vipdoc")

# Markets
MARKETS = ['sh', 'sz', 'bj']

# Backtest parameters
INITIAL_CAPITAL = 1_000_000
MAX_DAILY_BUYS = 3
MAX_SINGLE_POSITION = 0.25  # 25% per stock
MAX_TOTAL_POSITION = 0.75   # 75% total

# Costs
COMMISSION_RATE = 0.0003    # 万3 (双向)
STAMP_TAX_RATE = 0.001      # 千1 (卖出)
SLIPPAGE_BUY = 0.001        # 千1
SLIPPAGE_SELL = 0.001       # 千1

# Feature engineering
FEATURE_LOOKBACK_DAYS = 60
