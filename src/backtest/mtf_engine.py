"""
Multi-Timeframe Backtest Engine

Entry workflow:
1. Daily: ML ranking selects candidates
2. 60-min: Trend confirmation (must be UP)
3. 15-min: Entry timing (pullback bounce / breakout)
4. 5-min: Exit management

Execution: T+1 day, wait for 15-min entry signal, 
           buy at next 15-min open.
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Dict, Optional

from backtest.engine import BacktestEngine, Signal, Trade, Position, DailyRecord, BacktestResult
from backtest.exit_manager import ExitManager, create_exit_manager
from data.tdx_parser import Bar
from features.multi_timeframe import (
    TrendAnalyzer60M, EntryFinder15M,
    resample_to_60min, resample_to_15min, get_bars_for_date
)


@dataclass
class MTFSignal:
    """Multi-timeframe signal with entry timing"""
    code: str
    date: date                  # Signal date (T)
    score: float                # ML score
    buy_zone: tuple             # (low, high)
    stop_loss: float
    take_profit: float
    hold_time: int
    atr_pct: float


class MTFBacktestEngine(BacktestEngine):
    """
    Multi-timeframe backtest engine.
    
    Key difference from base engine:
    - Does NOT buy at T+1 open
    - Instead, monitors 15-min chart on T+1 for entry timing
    - Only enters on confirmed 15-min buy signal
    """
    
    def __init__(self, initial_capital: float = 1_000_000,
                 use_min5_exit: bool = True):
        super().__init__(initial_capital, use_min5_exit)
        self.trend_analyzer = TrendAnalyzer60M()
        self.entry_finder = EntryFinder15M()
        
        # Track pending signals (waiting for 15-min entry)
        self.pending_signals: Dict[str, MTFSignal] = {}
    
    def run_mtf(self, signals: List[Signal],
                all_day_bars: Dict[str, List[Bar]],
                all_min5_bars: Dict[str, List[Bar]]) -> 'BacktestResult':
        """
        Run multi-timeframe backtest.
        
        Args:
            signals: Daily signals (pre-filtered by ML)
            all_day_bars: Daily bars for all stocks
            all_min5_bars: 5-min bars for all stocks
        """
        # Build trading calendar from daily bars
        self.trading_days = self._build_trading_calendar(all_day_bars)
        if not self.trading_days:
            raise ValueError("No trading days found")
        
        # Group daily signals by date
        signals_by_date: Dict[date, List[Signal]] = {}
        for s in signals:
            if s.date not in signals_by_date:
                signals_by_date[s.date] = []
            signals_by_date[s.date].append(s)
        
        # Main loop
        for i, today in enumerate(self.trading_days):
            # Skip first days (need history)
            if i < 5:
                continue
            
            # 1. Morning: Check pending signals from previous day
            #    Monitor 15-min chart for entry timing
            self._check_pending_entries(today, all_day_bars, all_min5_bars)
            
            # 2. Check exits for existing positions
            self._check_mtf_exits(today, all_day_bars, all_min5_bars)
            
            # 3. Add new signals to pending (for next day entry)
            if today in signals_by_date:
                for s in signals_by_date[today]:
                    # Convert to MTFSignal (will be evaluated tomorrow)
                    self.pending_signals[s.code] = MTFSignal(
                        code=s.code,
                        date=today,
                        score=s.score,
                        buy_zone=s.buy_zone,
                        stop_loss=s.stop_loss,
                        take_profit=s.take_profit,
                        hold_time=s.hold_time,
                        atr_pct=s.atr_pct
                    )
            
            # 4. Record daily state
            self._record_daily_mtf(today, all_day_bars)
        
        # Close all remaining positions at end
        final_assets = self.cash + self._positions_value_mtf(all_day_bars)
        
        return BacktestResult(
            initial_capital=self.initial_capital,
            final_assets=final_assets,
            trades=self.trades,
            daily_records=self.daily_records
        )
    
    def _check_pending_entries(self, today: date,
                                all_day_bars: Dict[str, List[Bar]],
                                all_min5_bars: Dict[str, List[Bar]]):
        """Check pending signals for 15-min entry timing today"""
        to_remove = []
        
        # Get last 5 trading days for 60-min trend analysis
        today_idx = self.trading_days.index(today) if today in self.trading_days else -1
        recent_days = self.trading_days[max(0, today_idx - 4):today_idx + 1] if today_idx >= 0 else [today]
        
        for code, mtf_signal in self.pending_signals.items():
            # Only check signals from yesterday (T+1 entry)
            if mtf_signal.date >= today:
                continue
            
            min5_bars = all_min5_bars.get(code)
            if not min5_bars:
                to_remove.append(code)
                continue
            
            # Get today's 5-min bars
            today_min5 = get_bars_for_date(min5_bars, today)
            if len(today_min5) < 12:  # Need at least 1 hour
                continue
            
            # Get recent 5 days of 5-min bars for 60-min trend
            recent_min5 = []
            for d in recent_days:
                recent_min5.extend(get_bars_for_date(min5_bars, d))
            
            # Resample to 60-min and 15-min
            bars_60m = resample_to_60min(recent_min5) if len(recent_min5) >= 48 else []
            bars_15m = resample_to_15min(today_min5)
            
            if len(bars_60m) < 10 or len(bars_15m) < 4:
                continue
            
            # 1. Check 60-min trend (using 5 days of data)
            trend = self.trend_analyzer.analyze(bars_60m)
            if trend.direction != 'UP':
                continue  # Skip if trend not UP
            
            # 2. Check 15-min entry timing (using today's data only)
            entry = self.entry_finder.find_entry(bars_15m, trend)
            if not entry.should_enter:
                continue
            
            # 3. Execute entry at 15-min close price
            entry_price = entry.confidence * entry.entry_price + \
                         (1 - entry.confidence) * bars_15m[-1].open
            entry_price = min(entry_price, bars_15m[-1].high)
            entry_price = max(entry_price, bars_15m[-1].low)
            
            # Check buy zone
            low_zone = mtf_signal.buy_zone[0]
            high_zone = mtf_signal.buy_zone[1]
            daily_open = today_min5[0].open if today_min5 else entry_price
            if not (low_zone <= (entry_price - daily_open) / daily_open <= high_zone):
                continue
            
            # Execute buy
            self._execute_mtf_buy(code, entry_price, mtf_signal, today)
            to_remove.append(code)
        
        for code in to_remove:
            if code in self.pending_signals:
                del self.pending_signals[code]
    
    def _execute_mtf_buy(self, code: str, price: float,
                         mtf_signal: MTFSignal, today: date):
        """Execute buy order with risk checks"""
        # 1. Check if already holding this stock
        if code in self.positions:
            return
        
        # 2. Check daily buy limit
        today_buys = sum(1 for t in self.trades 
                        if t.action == 'BUY' and t.date == today)
        if today_buys >= self.MAX_DAILY_BUYS:
            return
        
        # 3. Check total position limit
        current_position_value = sum(
            p.shares * price for p in self.positions.values()
        )
        total_assets = self.cash + current_position_value
        if current_position_value >= total_assets * self.MAX_TOTAL_POSITION:
            return
        
        # 4. Calculate position size
        max_position_value = total_assets * self.MAX_SINGLE_POSITION
        shares = int(max_position_value / price / 100) * 100
        if shares < 100:
            return
        
        gross_amount = shares * price
        slippage = gross_amount * self.SLIPPAGE_BUY
        commission = gross_amount * self.COMMISSION_RATE
        total_cost = gross_amount + slippage + commission
        
        if total_cost > self.cash:
            return
        
        self.cash -= total_cost
        cost_price = total_cost / shares
        
        position = Position(
            code=code,
            shares=shares,
            cost_price=cost_price,
            entry_date=today,
            can_sell_date=today + timedelta(days=1),  # T+1
            signal=Signal(
                code=code,
                date=mtf_signal.date,
                buy_date=today,
                score=mtf_signal.score,
                buy_zone=mtf_signal.buy_zone,
                stop_loss=mtf_signal.stop_loss,
                take_profit=mtf_signal.take_profit,
                hold_time=mtf_signal.hold_time,
                confidence=0.7,
                atr_pct=mtf_signal.atr_pct
            ),
            highest_price=price,
            bars_held=0
        )
        
        self.positions[code] = position
        self.trades.append(Trade(
            code=code, action='BUY', date=today, price=price,
            shares=shares, amount=gross_amount,
            costs=slippage + commission
        ))
    
    def _check_mtf_exits(self, today: date,
                         all_day_bars: Dict[str, List[Bar]],
                         all_min5_bars: Dict[str, List[Bar]]):
        """Check exits using 5-min bars"""
        to_sell = []
        
        for code, pos in list(self.positions.items()):
            # T+1 check
            if pos.can_sell_date > today:
                continue
            
            exit_result = None
            
            if self.use_min5_exit and code in all_min5_bars:
                # Use 5-min bars for exit
                today_min5 = get_bars_for_date(all_min5_bars[code], today)
                if today_min5:
                    exit_mgr = create_exit_manager(pos.signal)
                    exit_result = exit_mgr.check_exit(
                        pos.cost_price, today_min5,
                        atr_pct=pos.signal.atr_pct,
                        bars_held=pos.bars_held,
                        highest_price=pos.highest_price
                    )
            
            if exit_result and exit_result.exited:
                to_sell.append((code, exit_result.exit_price, exit_result.reason))
            else:
                # Time exit check
                pos.bars_held += 48
                if pos.bars_held >= pos.signal.hold_time:
                    # Sell at today's close
                    today_bar = self._find_today_bar(all_day_bars.get(code, []), today)
                    if today_bar:
                        to_sell.append((code, today_bar.close, 'TIME_EXIT'))
        
        # Execute sells
        for code, price, reason in to_sell:
            self._execute_sell(code, price, today, reason)
    
    def _execute_sell(self, code: str, price: float, today: date, reason: str):
        """Execute sell order"""
        if code not in self.positions:
            return
        
        pos = self.positions[code]
        gross_amount = pos.shares * price
        slippage = gross_amount * self.SLIPPAGE_SELL
        commission = gross_amount * self.COMMISSION_RATE
        stamp_tax = gross_amount * self.STAMP_TAX_RATE
        total_costs = slippage + commission + stamp_tax
        
        self.cash += gross_amount - total_costs
        
        self.trades.append(Trade(
            code=code, action='SELL', date=today, price=price,
            shares=pos.shares, amount=gross_amount,
            costs=total_costs, reason=reason
        ))
        
        del self.positions[code]
    
    def _record_daily_mtf(self, today: date, all_day_bars: Dict[str, List[Bar]]):
        """Record daily portfolio state"""
        positions_value = self._positions_value_mtf(all_day_bars)
        self.daily_records.append(DailyRecord(
            date=today,
            cash=self.cash,
            positions_value=positions_value,
            total_assets=self.cash + positions_value,
            num_positions=len(self.positions)
        ))
    
    def _positions_value_mtf(self, all_day_bars: Dict[str, List[Bar]]) -> float:
        """Calculate current market value of all positions"""
        total = 0.0
        for code, pos in self.positions.items():
            day_bars = all_day_bars.get(code, [])
            if not day_bars:
                total += pos.shares * pos.cost_price
                continue
            # Use last available close
            total += pos.shares * day_bars[-1].close
        return total
    
    @staticmethod
    def _find_today_bar(day_bars: List[Bar], today: date) -> Optional[Bar]:
        for b in day_bars:
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d == today:
                return b
        return None
