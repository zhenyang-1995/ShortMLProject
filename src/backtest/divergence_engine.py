"""
Divergence-Based Backtest Engine

Event-driven backtest that trades on multi-timeframe divergence signals.

Rules:
- Bullish divergence (resonance >= 1) → Buy next day open (20% position)
- Neckline breakout → Add position (+10%) 
- Bearish divergence (resonance >= 1) → Reduce position (sell 50%)
- Neckline breakdown → Clear position (sell 100%)
"""
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

from data.tdx_parser import Bar
from backtest.engine import BacktestEngine, Signal as BaseSignal, Trade, Position, DailyRecord, BacktestResult
from technical.mtf_divergence import MTFDivergenceScanner, MTFDivergenceResult, DivergenceSignalAggregator
from technical.divergence import NecklineTracker


@dataclass
class DivergencePosition:
    """Extended position tracking for divergence strategy"""
    code: str
    shares: int = 0
    avg_cost: float = 0.0
    entry_date: Optional[date] = None
    total_invested: float = 0.0
    # Divergence tracking
    bullish_signals: List = field(default_factory=list)
    bearish_signals: List = field(default_factory=list)
    neckline_level: float = 0.0
    neckline_type: str = ''  # 'BULLISH' or 'BEARISH'


class DivergenceBacktestEngine:
    """
    Backtest engine for divergence-based trading strategy.
    
    Uses daily scanning of multi-timeframe divergence signals.
    """
    
    # Cost parameters (same as base engine)
    COMMISSION_RATE = 0.0003
    STAMP_TAX_RATE = 0.001
    SLIPPAGE_BUY = 0.001
    SLIPPAGE_SELL = 0.001
    
    # Position sizing
    INITIAL_POSITION_PCT = 0.20   # 20% for initial buy
    ADD_POSITION_PCT = 0.10       # 10% for add on breakout
    REDUCE_POSITION_PCT = 0.50    # Sell 50% on bearish divergence
    
    def __init__(self, initial_capital: float = 1_000_000,
                 min_resonance_buy: int = 1,
                 min_resonance_sell: int = 1):
        """
        Args:
            initial_capital: Starting capital
            min_resonance_buy: Minimum bullish resonance to buy (1=any TF, 2=dual, 3=triple)
            min_resonance_sell: Minimum bearish resonance to sell
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, DivergencePosition] = {}
        self.trades: List[Trade] = []
        self.daily_records: List[DailyRecord] = []
        self.min_resonance_buy = min_resonance_buy
        self.min_resonance_sell = min_resonance_sell
        self.trading_days: List[date] = []
        
        # Scanner
        self.scanner = MTFDivergenceScanner(timeframes=[15, 30, 60])
        self.aggregator = DivergenceSignalAggregator(self.scanner)
    
    def run(self, all_day_bars: Dict[str, List[Bar]],
            all_min5_bars: Dict[str, List[Bar]],
            date_range: Optional[List[date]] = None) -> BacktestResult:
        """
        Run divergence backtest
        
        Args:
            all_day_bars: {code: [Bar, ...]} Daily bars
            all_min5_bars: {code: [Bar, ...]} 5-minute bars
            date_range: Optional date range
        
        Returns:
            BacktestResult
        """
        # Build trading calendar from daily bars
        self.trading_days = self._build_trading_calendar(all_day_bars)
        if not self.trading_days:
            raise ValueError("No trading days found")
        
        if date_range and len(date_range) >= 2:
            self.trading_days = [d for d in self.trading_days if date_range[0] <= d <= date_range[1]]
        
        # Pre-scan divergence signals for all days
        print("Pre-scanning divergence signals...")
        divergence_by_date: Dict[date, Dict[str, MTFDivergenceResult]] = {}
        
        for today in self.trading_days:
            # Use min5 bars up to and including today
            daily_min5 = {}
            for code, bars in all_min5_bars.items():
                # Filter bars up to today
                filtered = [b for b in bars if b.dt.date() <= today]
                if len(filtered) >= 200:
                    daily_min5[code] = filtered
            
            if daily_min5:
                divergence_by_date[today] = self.aggregator.aggregate(daily_min5, today)
        
        print(f"Scan complete. Running backtest on {len(self.trading_days)} days...")
        
        # Main loop
        for today in self.trading_days:
            # Step 1: Check neckline breakouts/breakdowns for existing positions
            self._check_necklines(today, all_day_bars)
            
            # Step 2: Process divergence signals (execute next day open)
            if today in divergence_by_date:
                daily_div = divergence_by_date[today]
                self._process_divergence_signals(today, daily_div, all_day_bars)
            
            # Step 3: Record daily snapshot
            self._record_daily(today, all_day_bars)
        
        # Final valuation
        final_assets = self._calc_total_assets(self.trading_days[-1], all_day_bars)
        
        return BacktestResult(
            initial_capital=self.initial_capital,
            final_assets=final_assets,
            trades=self.trades,
            daily_records=self.daily_records
        )
    
    def _process_divergence_signals(self, today: date, 
                                     daily_div: Dict[str, MTFDivergenceResult],
                                     all_day_bars: Dict[str, List[Bar]]):
        """Process divergence signals for the day"""
        # Sort by resonance strength
        candidates = []
        for code, result in daily_div.items():
            if result.bullish_resonance >= self.min_resonance_buy:
                candidates.append((code, result, 'BUY', result.max_bullish_strength))
            if result.bearish_resonance >= self.min_resonance_sell and code in self.positions:
                candidates.append((code, result, 'SELL', result.max_bearish_strength))
        
        # Sort buys by strength desc, sells by strength desc
        buys = [(c, r, s) for c, r, t, s in candidates if t == 'BUY']
        sells = [(c, r, s) for c, r, t, s in candidates if t == 'SELL']
        
        buys.sort(key=lambda x: x[2], reverse=True)
        sells.sort(key=lambda x: x[2], reverse=True)
        
        # Execute sells first (free up cash)
        for code, result, strength in sells:
            self._reduce_position(today, code, all_day_bars, result)
        
        # Execute buys
        for code, result, strength in buys[:3]:  # Max 3 buys per day
            if code in self.positions:
                continue  # Already holding
            self._open_position(today, code, all_day_bars, result)
    
    def _open_position(self, today: date, code: str, 
                       all_day_bars: Dict[str, List[Bar]], 
                       div_result: MTFDivergenceResult):
        """Open new position on bullish divergence"""
        today_bar = self._get_bar(all_day_bars, code, today)
        if today_bar is None:
            return
        
        # Buy at open with slippage
        entry_price = today_bar.open * (1 + self.SLIPPAGE_BUY)
        
        # Position size: 20% of current capital
        position_value = self.cash * self.INITIAL_POSITION_PCT
        shares = int(position_value / entry_price / 100) * 100  # Round to 100 shares
        
        if shares < 100:
            return
        
        amount = shares * entry_price
        commission = amount * self.COMMISSION_RATE
        total_cost = amount + commission
        
        if total_cost > self.cash:
            return
        
        self.cash -= total_cost
        
        pos = DivergencePosition(
            code=code,
            shares=shares,
            avg_cost=entry_price,
            entry_date=today,
            total_invested=total_cost,
            bullish_signals=[s for s in (div_result.signals_15m + div_result.signals_30m + 
                                          div_result.signals_60m) if s.type == 'BULLISH']
        )
        
        # Set neckline from strongest bullish signal
        bull_signals = [s for s in (div_result.signals_15m + div_result.signals_30m + 
                                     div_result.signals_60m) if s.type == 'BULLISH']
        if bull_signals:
            strongest = max(bull_signals, key=lambda s: s.strength)
            pos.neckline_level = strongest.neckline_price
            pos.neckline_type = 'BULLISH'
        
        self.positions[code] = pos
        
        self.trades.append(Trade(
            code=code, action='BUY', date=today, price=entry_price,
            shares=shares, amount=amount, costs=commission,
            reason=f'BULLISH_DIV_R{div_result.bullish_resonance}'
        ))
    
    def _reduce_position(self, today: date, code: str,
                         all_day_bars: Dict[str, List[Bar]],
                         div_result: MTFDivergenceResult):
        """Reduce position on bearish divergence (sell 50%)"""
        if code not in self.positions:
            return
        
        pos = self.positions[code]
        if pos.shares <= 0:
            return
        
        today_bar = self._get_bar(all_day_bars, code, today)
        if today_bar is None:
            return
        
        # Sell 50% of position
        sell_shares = int(pos.shares * self.REDUCE_POSITION_PCT / 100) * 100
        if sell_shares < 100:
            sell_shares = pos.shares  # Sell all if too small
        
        exit_price = today_bar.open * (1 - self.SLIPPAGE_SELL)
        amount = sell_shares * exit_price
        commission = amount * self.COMMISSION_RATE
        stamp_tax = amount * self.STAMP_TAX_RATE
        total_costs = commission + stamp_tax
        
        self.cash += amount - total_costs
        pos.shares -= sell_shares
        
        if pos.shares <= 0:
            del self.positions[code]
        
        self.trades.append(Trade(
            code=code, action='SELL', date=today, price=exit_price,
            shares=sell_shares, amount=amount, costs=total_costs,
            reason=f'BEARISH_DIV_R{div_result.bearish_resonance}'
        ))
    
    def _check_necklines(self, today: date, all_day_bars: Dict[str, List[Bar]]):
        """Check neckline breakouts/breakdowns for existing positions"""
        for code, pos in list(self.positions.items()):
            if pos.neckline_level <= 0:
                continue
            
            today_bar = self._get_bar(all_day_bars, code, today)
            if today_bar is None:
                continue
            
            if pos.neckline_type == 'BULLISH':
                # Breakout = close above neckline → add position
                if today_bar.close > pos.neckline_level:
                    self._add_position(today, code, all_day_bars)
                    pos.neckline_level = 0  # Reset after triggered
            else:
                # Breakdown = close below neckline → clear position
                if today_bar.close < pos.neckline_level:
                    self._clear_position(today, code, all_day_bars)
    
    def _add_position(self, today: date, code: str, all_day_bars: Dict[str, List[Bar]]):
        """Add to existing position on neckline breakout"""
        if code not in self.positions:
            return
        
        pos = self.positions[code]
        today_bar = self._get_bar(all_day_bars, code, today)
        if today_bar is None:
            return
        
        entry_price = today_bar.open * (1 + self.SLIPPAGE_BUY)
        add_value = self.cash * self.ADD_POSITION_PCT
        add_shares = int(add_value / entry_price / 100) * 100
        
        if add_shares < 100:
            return
        
        amount = add_shares * entry_price
        commission = amount * self.COMMISSION_RATE
        total_cost = amount + commission
        
        if total_cost > self.cash:
            return
        
        self.cash -= total_cost
        
        # Update average cost
        total_shares = pos.shares + add_shares
        pos.avg_cost = (pos.avg_cost * pos.shares + entry_price * add_shares) / total_shares
        pos.shares = total_shares
        pos.total_invested += total_cost
        
        self.trades.append(Trade(
            code=code, action='BUY', date=today, price=entry_price,
            shares=add_shares, amount=amount, costs=commission,
            reason='NECKLINE_BREAKOUT_ADD'
        ))
    
    def _clear_position(self, today: date, code: str, all_day_bars: Dict[str, List[Bar]]):
        """Clear entire position on neckline breakdown"""
        if code not in self.positions:
            return
        
        pos = self.positions[code]
        today_bar = self._get_bar(all_day_bars, code, today)
        if today_bar is None:
            return
        
        exit_price = today_bar.open * (1 - self.SLIPPAGE_SELL)
        amount = pos.shares * exit_price
        commission = amount * self.COMMISSION_RATE
        stamp_tax = amount * self.STAMP_TAX_RATE
        total_costs = commission + stamp_tax
        
        self.cash += amount - total_costs
        
        self.trades.append(Trade(
            code=code, action='SELL', date=today, price=exit_price,
            shares=pos.shares, amount=amount, costs=total_costs,
            reason='NECKLINE_BREAKDOWN_CLEAR'
        ))
        
        del self.positions[code]
    
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _get_bar(self, all_bars: Dict[str, List[Bar]], code: str, d: date) -> Optional[Bar]:
        """Get bar for a specific stock and date"""
        bars = all_bars.get(code)
        if not bars:
            return None
        for b in bars:
            bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if bd == d:
                return b
        return None
    
    def _build_trading_calendar(self, all_day_bars: Dict[str, List[Bar]]) -> List[date]:
        """Build sorted list of trading days"""
        days = set()
        for bars in all_day_bars.values():
            for b in bars:
                days.add(b.dt.date() if hasattr(b.dt, 'date') else b.dt)
        return sorted(days)
    
    def _calc_total_assets(self, today: date, all_day_bars: Dict[str, List[Bar]]) -> float:
        """Calculate total assets = cash + market value of positions"""
        total = self.cash
        for code, pos in self.positions.items():
            bar = self._get_bar(all_day_bars, code, today)
            if bar:
                total += pos.shares * bar.close
        return total
    
    def _record_daily(self, today: date, all_day_bars: Dict[str, List[Bar]]):
        """Record daily portfolio snapshot"""
        positions_value = 0.0
        for code, pos in self.positions.items():
            bar = self._get_bar(all_day_bars, code, today)
            if bar:
                positions_value += pos.shares * bar.close
        
        self.daily_records.append(DailyRecord(
            date=today,
            cash=self.cash,
            positions_value=positions_value,
            total_assets=self.cash + positions_value,
            num_positions=len(self.positions)
        ))
