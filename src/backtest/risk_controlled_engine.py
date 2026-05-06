"""
Risk-Controlled Backtest Engine

Adds multi-layer risk management to the base backtest engine:
1. Market regime-based position sizing
2. Drawdown-based position reduction
3. Volatility-based position adjustment
4. Consecutive loss protection
5. Portfolio-level stop loss
"""
from dataclasses import dataclass, field
from datetime import date
from typing import List, Dict, Optional, Tuple
from collections import deque
import numpy as np

from backtest.engine import BacktestEngine, Signal, Trade, Position, DailyRecord, BacktestResult
from data.tdx_parser import Bar


@dataclass
class RiskConfig:
    """Risk control configuration"""
    # Market regime position sizing
    enable_market_sizing: bool = True
    bullish_threshold: float = 0.55      # >55% stocks positive = bullish
    bearish_threshold: float = 0.40      # <40% stocks positive = bearish
    bullish_position_pct: float = 1.0    # Full position in bullish market
    neutral_position_pct: float = 0.6    # 60% in neutral market
    bearish_position_pct: float = 0.2    # 20% in bearish market
    
    # Drawdown-based reduction
    enable_drawdown_control: bool = True
    dd_level1: float = 0.03              # 3% drawdown → reduce to 70%
    dd_level2: float = 0.05              # 5% drawdown → reduce to 40%
    dd_level3: float = 0.08              # 8% drawdown → reduce to 10%
    
    # Volatility-based adjustment
    enable_volatility_control: bool = True
    vol_lookback: int = 20               # 20-day volatility lookback
    vol_target: float = 0.015            # Target daily volatility (1.5%)
    max_vol_multiplier: float = 1.5      # Max position multiplier
    min_vol_multiplier: float = 0.3      # Min position multiplier
    
    # Consecutive loss protection
    enable_loss_protection: bool = True
    max_consecutive_losses: int = 3      # After 3 consecutive losing trades
    loss_reduction_factor: float = 0.5   # Reduce position by 50%
    
    # Portfolio stop loss
    enable_portfolio_stop: bool = True
    portfolio_stop_pct: float = 0.02     # 2% daily portfolio loss = stop trading
    portfolio_stop_cooldown: int = 3     # Cooldown days after portfolio stop
    
    # Single position limits
    max_single_position_pct: float = 0.25   # Max 25% per stock
    max_total_positions: int = 5            # Max 5 concurrent positions
    max_daily_buys: int = 3                 # Max 3 new buys per day


class RiskControlledEngine:
    """
    Risk-controlled backtest engine with multi-layer protection.
    Wraps the base BacktestEngine with risk management.
    """
    
    COMMISSION_RATE = 0.0003
    STAMP_TAX_RATE = 0.001
    SLIPPAGE_BUY = 0.001
    SLIPPAGE_SELL = 0.001
    
    def __init__(self, initial_capital: float = 1_000_000,
                 risk_config: Optional[RiskConfig] = None):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.daily_records: List[DailyRecord] = []
        self.risk_config = risk_config or RiskConfig()
        
        # Risk tracking
        self.peak_assets = initial_capital
        self.current_drawdown = 0.0
        self.consecutive_losses = 0
        self.portfolio_stop_cooldown = 0
        self.daily_pnl_history = deque(maxlen=20)
        self.trade_pnl_history = deque(maxlen=10)
        
        # Position sizing multiplier (0.0 - 1.0)
        self.position_multiplier = 1.0
    
    def run(self, signals: List[Signal],
            all_day_bars: Dict[str, List[Bar]],
            date_range: Optional[List[date]] = None) -> BacktestResult:
        """Run risk-controlled backtest"""
        # Build calendar
        trading_days = self._build_calendar(all_day_bars)
        if date_range and len(date_range) >= 2:
            trading_days = [d for d in trading_days if date_range[0] <= d <= date_range[1]]
        
        # Group signals by buy_date
        signals_by_date: Dict[date, List[Signal]] = {}
        for s in signals:
            if s.buy_date not in signals_by_date:
                signals_by_date[s.buy_date] = []
            signals_by_date[s.buy_date].append(s)
        
        for today in trading_days:
            # Pre-market risk assessment
            self._update_risk_state(today, all_day_bars, trading_days)
            
            # Sell first
            self._sell_positions(today, all_day_bars)
            
            # Buy new signals (with risk controls)
            if today in signals_by_date:
                daily_signals = signals_by_date[today]
                daily_signals.sort(key=lambda x: x.score, reverse=True)
                self._buy_signals(today, daily_signals, all_day_bars)
            
            # Record daily
            self._record_daily(today, all_day_bars)
        
        final_assets = self._calc_assets(trading_days[-1], all_day_bars)
        return BacktestResult(
            initial_capital=self.initial_capital,
            final_assets=final_assets,
            trades=self.trades,
            daily_records=self.daily_records
        )
    
    def _update_risk_state(self, today: date, all_day_bars: Dict[str, List[Bar]],
                           trading_days: List[date]):
        """Update all risk controls before trading"""
        cfg = self.risk_config
        multipliers = []
        
        # 1. Market regime sizing
        if cfg.enable_market_sizing:
            mkt_multi = self._compute_market_multiplier(today, all_day_bars)
            multipliers.append(mkt_multi)
        
        # 2. Drawdown control
        if cfg.enable_drawdown_control:
            dd_multi = self._compute_drawdown_multiplier()
            multipliers.append(dd_multi)
        
        # 3. Volatility adjustment
        if cfg.enable_volatility_control:
            vol_multi = self._compute_volatility_multiplier()
            multipliers.append(vol_multi)
        
        # 4. Consecutive loss protection
        if cfg.enable_loss_protection:
            loss_multi = self._compute_loss_multiplier()
            multipliers.append(loss_multi)
        
        # 5. Portfolio stop cooldown
        if cfg.enable_portfolio_stop and self.portfolio_stop_cooldown > 0:
            self.portfolio_stop_cooldown -= 1
            multipliers.append(0.0)  # No trading during cooldown
        
        # Combined multiplier: use minimum (most conservative)
        self.position_multiplier = min(multipliers) if multipliers else 1.0
    
    def _compute_market_multiplier(self, today: date, 
                                    all_day_bars: Dict[str, List[Bar]]) -> float:
        """Compute position multiplier based on market breadth"""
        cfg = self.risk_config
        positive = 0
        total = 0
        
        for code, bars in all_day_bars.items():
            bar = self._get_bar(bars, today)
            if bar and len(bars) > 1:
                idx = next((i for i, b in enumerate(bars) 
                           if (b.dt.date() if hasattr(b.dt, 'date') else b.dt) == today), -1)
                if idx > 0:
                    prev = bars[idx - 1].close
                    if prev > 0:
                        day_ret = (bar.close - prev) / prev
                        if day_ret > 0:
                            positive += 1
                        total += 1
        
        if total == 0:
            return cfg.neutral_position_pct
        
        ratio = positive / total
        if ratio >= cfg.bullish_threshold:
            return cfg.bullish_position_pct
        elif ratio <= cfg.bearish_threshold:
            return cfg.bearish_position_pct
        else:
            return cfg.neutral_position_pct
    
    def _compute_drawdown_multiplier(self) -> float:
        """Reduce position based on current drawdown from peak"""
        cfg = self.risk_config
        
        if self.current_drawdown >= cfg.dd_level3:
            return 0.1
        elif self.current_drawdown >= cfg.dd_level2:
            return 0.4
        elif self.current_drawdown >= cfg.dd_level1:
            return 0.7
        else:
            return 1.0
    
    def _compute_volatility_multiplier(self) -> float:
        """Adjust position based on recent portfolio volatility"""
        cfg = self.risk_config
        
        if len(self.daily_pnl_history) < 5:
            return 1.0
        
        recent_pnl = list(self.daily_pnl_history)
        vol = np.std(recent_pnl) if len(recent_pnl) > 1 else 0
        
        if vol <= 0:
            return 1.0
        
        # Target vol / actual vol
        ratio = cfg.vol_target / vol
        # Clamp to range
        return max(cfg.min_vol_multiplier, min(cfg.max_vol_multiplier, ratio))
    
    def _compute_loss_multiplier(self) -> float:
        """Reduce position after consecutive losses"""
        cfg = self.risk_config
        
        if self.consecutive_losses >= cfg.max_consecutive_losses:
            return cfg.loss_reduction_factor
        return 1.0
    
    def _sell_positions(self, today: date, all_day_bars: Dict[str, List[Bar]]):
        """Sell positions based on exit rules"""
        for code, pos in list(self.positions.items()):
            if pos.can_sell_date > today:
                continue
            
            bar = self._get_bar(all_day_bars.get(code, []), today)
            if not bar:
                continue
            
            exit_price, exit_reason = self._check_exit(pos, bar)
            
            if exit_reason:
                self._execute_sell(code, pos, today, exit_price, exit_reason)
    
    def _check_exit(self, pos: Position, bar: Bar) -> Tuple[float, str]:
        """Check exit conditions"""
        entry = pos.cost_price
        
        # Stop loss
        stop_price = entry * (1 + pos.signal.stop_loss)
        if bar.low <= stop_price:
            return stop_price, 'STOP_LOSS'
        
        # Take profit
        profit_price = entry * (1 + pos.signal.take_profit)
        if bar.high >= profit_price:
            return profit_price, 'TAKE_PROFIT'
        
        # Time exit
        if hasattr(pos, 'bars_held') and pos.bars_held >= pos.signal.hold_time:
            return bar.close, 'TIME_EXIT'
        
        # Portfolio stop: if today's loss is too big
        cfg = self.risk_config
        if cfg.enable_portfolio_stop:
            current_pnl = (bar.close - entry) / entry
            if current_pnl <= -cfg.portfolio_stop_pct:
                return bar.close, 'PORTFOLIO_STOP'
        
        return 0.0, ''
    
    def _buy_signals(self, today: date, signals: List[Signal], 
                     all_day_bars: Dict[str, List[Bar]]):
        """Buy signals with risk controls"""
        cfg = self.risk_config
        
        # Check portfolio stop cooldown
        if cfg.enable_portfolio_stop and self.portfolio_stop_cooldown > 0:
            return
        
        # Check max positions
        if len(self.positions) >= cfg.max_total_positions:
            return
        
        daily_buys = 0
        
        for sig in signals:
            if daily_buys >= cfg.max_daily_buys:
                break
            
            if sig.code in self.positions:
                continue
            
            bar = self._get_bar(all_day_bars.get(sig.code, []), today)
            if not bar:
                continue
            
            # Entry price with slippage
            entry_price = bar.open * (1 + self.SLIPPAGE_BUY)
            
            # Position size with risk multiplier
            base_position = self.cash * cfg.max_single_position_pct
            position_value = base_position * self.position_multiplier
            
            shares = int(position_value / entry_price / 100) * 100
            if shares < 100:
                continue
            
            amount = shares * entry_price
            commission = amount * self.COMMISSION_RATE
            total_cost = amount + commission
            
            if total_cost > self.cash:
                continue
            
            self.cash -= total_cost
            
            pos = Position(
                code=sig.code,
                shares=shares,
                cost_price=entry_price,
                entry_date=today,
                can_sell_date=today,  # T+0 for simplicity (or T+1 if needed)
                signal=sig,
                highest_price=entry_price
            )
            pos.bars_held = 0
            self.positions[sig.code] = pos
            
            self.trades.append(Trade(
                code=sig.code, action='BUY', date=today,
                price=entry_price, shares=shares,
                amount=amount, costs=commission, reason=''
            ))
            
            daily_buys += 1
    
    def _execute_sell(self, code: str, pos: Position, today: date,
                      exit_price: float, reason: str):
        """Execute sell and update risk tracking"""
        amount = pos.shares * exit_price
        commission = amount * self.COMMISSION_RATE
        stamp_tax = amount * self.STAMP_TAX_RATE
        costs = commission + stamp_tax
        
        self.cash += amount - costs
        
        # Track P&L for risk management
        pnl = (exit_price - pos.cost_price) / pos.cost_price
        self.trade_pnl_history.append(pnl)
        
        if pnl < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        
        # Check portfolio stop trigger
        if reason == 'PORTFOLIO_STOP':
            self.portfolio_stop_cooldown = self.risk_config.portfolio_stop_cooldown
        
        self.trades.append(Trade(
            code=code, action='SELL', date=today,
            price=exit_price, shares=pos.shares,
            amount=amount, costs=costs, reason=reason
        ))
        
        del self.positions[code]
    
    def _record_daily(self, today: date, all_day_bars: Dict[str, List[Bar]]):
        """Record daily snapshot and update drawdown"""
        positions_value = 0.0
        for code, pos in self.positions.items():
            bar = self._get_bar(all_day_bars.get(code, []), today)
            if bar:
                positions_value += pos.shares * bar.close
                # Update bars held
                if hasattr(pos, 'bars_held'):
                    pos.bars_held += 1
        
        total_assets = self.cash + positions_value
        
        # Update peak and drawdown
        if total_assets > self.peak_assets:
            self.peak_assets = total_assets
        self.current_drawdown = (self.peak_assets - total_assets) / self.peak_assets
        
        # Track daily P&L for volatility
        if self.daily_records:
            prev_assets = self.daily_records[-1].total_assets
            daily_pnl = (total_assets - prev_assets) / prev_assets
            self.daily_pnl_history.append(daily_pnl)
        
        self.daily_records.append(DailyRecord(
            date=today,
            cash=self.cash,
            positions_value=positions_value,
            total_assets=total_assets,
            num_positions=len(self.positions)
        ))
    
    def _get_bar(self, bars: List[Bar], d: date) -> Optional[Bar]:
        for b in bars:
            bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if bd == d:
                return b
        return None
    
    def _build_calendar(self, all_day_bars: Dict[str, List[Bar]]) -> List[date]:
        days = set()
        for bars in all_day_bars.values():
            for b in bars:
                days.add(b.dt.date() if hasattr(b.dt, 'date') else b.dt)
        return sorted(days)
    
    def _calc_assets(self, today: date, all_day_bars: Dict[str, List[Bar]]) -> float:
        total = self.cash
        for code, pos in self.positions.items():
            bar = self._get_bar(all_day_bars.get(code, []), today)
            if bar:
                total += pos.shares * bar.close
        return total
