"""
Multi-Layer Exit Manager

Implements 4 exit types based on 5-minute bar-by-bar checking:
1. Hard stop-loss: price hits entry * (1 + stop_loss_pct)
2. Fixed take-profit: price hits entry * (1 + take_profit_pct)
3. Trailing stop: profit exceeded trigger, then retraced retain ratio
4. Time exit: max hold bars reached

Exit checking is done bar-by-bar in chronological order to avoid lookahead bias.
"""

from dataclasses import dataclass
from datetime import date
from typing import List, Optional, Tuple

from data.tdx_parser import Bar


@dataclass
class ExitResult:
    """Result of exit check"""
    exited: bool
    exit_price: float = 0.0
    reason: str = ''
    exit_bar_idx: int = -1           # Which 5-min bar triggered exit
    max_profit_pct: float = 0.0      # Highest unrealized P&L during the day


class ExitManager:
    """
    Multi-layer exit manager with bar-by-bar 5-minute checking.

    Dynamic parameters (based on ATR):
        stop_loss_pct   = -1.5 * atr_pct
        take_profit_pct = +3.0 * atr_pct  (2:1 reward/risk)
        trailing_trigger = +1.5 * atr_pct  (50% of take profit)
        trailing_retain = 0.50            (keep 50% of max profit)

    Tiered trailing stop (for enhanced mode):
        profit < 10%  -> retracement threshold 7%
        profit < 20%  -> retracement threshold 10%
        profit >= 20% -> retracement threshold 15%
    """

    # Default static parameters (fallback if atr not provided)
    DEFAULT_STOP_LOSS = -0.04         # -4%
    DEFAULT_TAKE_PROFIT = 0.06        # +6%
    DEFAULT_TRAILING_TRIGGER = 0.03   # +3%
    DEFAULT_TRAILING_RETAIN = 0.50    # Keep 50% of profit
    DEFAULT_MAX_HOLD_BARS = 48 * 2    # 2 trading days (in 5-min bars)

    def __init__(self, stop_loss_pct: Optional[float] = None,
                 take_profit_pct: Optional[float] = None,
                 trailing_trigger_pct: Optional[float] = None,
                 trailing_retain_ratio: Optional[float] = None,
                 max_hold_bars: Optional[int] = None,
                 use_atr: bool = True,
                 use_tiered_trailing: bool = False,
                 tiered_thresholds: Optional[List[tuple]] = None):
        """
        Args:
            stop_loss_pct: Hard stop loss percentage (e.g., -0.04)
            take_profit_pct: Fixed take profit percentage (e.g., 0.06)
            trailing_trigger_pct: Profit level to activate trailing stop
            trailing_retain_ratio: Fraction of max profit to retain (0-1)
            max_hold_bars: Maximum holding bars (5-min bars)
            use_atr: Whether to dynamically adjust params based on ATR
            use_tiered_trailing: Whether to use tiered trailing stop thresholds
            tiered_thresholds: List of (profit_threshold, retracement_threshold) tuples.
                               E.g. [(0.10, 0.07), (0.20, 0.10), (999, 0.15)]
        """
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trailing_trigger_pct = trailing_trigger_pct
        self.trailing_retain_ratio = trailing_retain_ratio or self.DEFAULT_TRAILING_RETAIN
        self.max_hold_bars = max_hold_bars or self.DEFAULT_MAX_HOLD_BARS
        self.use_atr = use_atr
        self.use_tiered_trailing = use_tiered_trailing
        self.tiered_thresholds = tiered_thresholds or [(0.10, 0.07), (0.20, 0.10), (999.0, 0.15)]

    def compute_params(self, atr_pct: float) -> dict:
        """Compute dynamic exit parameters based on ATR"""
        if not self.use_atr or atr_pct <= 0:
            return {
                'stop_loss': self.stop_loss_pct or self.DEFAULT_STOP_LOSS,
                'take_profit': self.take_profit_pct or self.DEFAULT_TAKE_PROFIT,
                'trailing_trigger': self.trailing_trigger_pct or self.DEFAULT_TRAILING_TRIGGER,
                'trailing_retain': self.trailing_retain_ratio,
            }

        return {
            'stop_loss': -1.5 * atr_pct,
            'take_profit': 3.0 * atr_pct,
            'trailing_trigger': 1.5 * atr_pct,
            'trailing_retain': self.trailing_retain_ratio,
        }

    def check_exit(self, entry_price: float, min5_bars: List[Bar],
                   atr_pct: float = 0.02,
                   bars_held: int = 0,
                   highest_price: float = None) -> ExitResult:
        """
        Check if position should be exited, bar-by-bar.

        Priority (document Ch11.2):
        1. Stop loss (highest priority - protect capital)
        2. Take profit (second priority - lock in gains)
        3. Trailing stop (third - let winners run but protect profit)
        4. Time exit (lowest - mechanical cutoff)

        Args:
            entry_price: Entry price
            min5_bars: 5-minute bars for the exit day (T+1 or later)
            atr_pct: ATR percentage for dynamic sizing
            bars_held: Number of 5-min bars already held
            highest_price: Highest price seen so far (for trailing stop)

        Returns:
            ExitResult
        """
        if not min5_bars:
            return ExitResult(exited=False)

        params = self.compute_params(atr_pct)
        stop_price = entry_price * (1 + params['stop_loss'])
        profit_price = entry_price * (1 + params['take_profit'])
        trailing_trigger_price = entry_price * (1 + params['trailing_trigger'])
        trailing_retain = params['trailing_retain']

        # Track highest price and trailing stop level
        max_price = highest_price if highest_price else entry_price
        trailing_active = max_price >= trailing_trigger_price
        trailing_stop = 0.0
        if trailing_active:
            max_profit = max_price - entry_price
            trailing_stop = entry_price + max_profit * trailing_retain

        max_profit_pct = 0.0

        for idx, bar in enumerate(min5_bars):
            # Update tracking
            max_price = max(max_price, bar.high)
            current_profit_pct = (bar.close - entry_price) / entry_price
            max_profit_pct = max(max_profit_pct, current_profit_pct)

            # Update trailing stop if newly activated
            if not trailing_active and max_price >= trailing_trigger_price:
                trailing_active = True
                max_profit = max_price - entry_price
                trailing_stop = entry_price + max_profit * trailing_retain

            # Recompute trailing stop if price goes higher
            if trailing_active:
                current_profit = max_price - entry_price
                new_trailing = entry_price + current_profit * trailing_retain
                if new_trailing > trailing_stop:
                    trailing_stop = new_trailing

            # Check exit conditions in priority order
            # 1. Stop loss: low <= stop_price
            if bar.low <= stop_price:
                return ExitResult(
                    exited=True,
                    exit_price=stop_price,
                    reason='STOP_LOSS',
                    exit_bar_idx=idx,
                    max_profit_pct=max_profit_pct
                )

            # 2. Take profit: high >= profit_price
            if bar.high >= profit_price:
                return ExitResult(
                    exited=True,
                    exit_price=profit_price,
                    reason='TAKE_PROFIT',
                    exit_bar_idx=idx,
                    max_profit_pct=max_profit_pct
                )

            # 3. Trailing stop: trailing active and low <= trailing_stop
            if trailing_active and bar.low <= trailing_stop:
                return ExitResult(
                    exited=True,
                    exit_price=trailing_stop,
                    reason='TRAILING_STOP',
                    exit_bar_idx=idx,
                    max_profit_pct=max_profit_pct
                )

        # Re-check trailing stop after loop for daily-bar fallback (if no 5-min bars)
        # This path is handled by the caller; we only check time-exit here.
        # If tiered trailing is enabled, the caller must use check_exit_daily().

        # 4. Time exit: check if max hold time exceeded
        total_bars = bars_held + len(min5_bars)
        if total_bars >= self.max_hold_bars:
            # Exit at last bar's close
            last_close = min5_bars[-1].close
            return ExitResult(
                exited=True,
                exit_price=last_close,
                reason='TIME_EXIT',
                exit_bar_idx=len(min5_bars) - 1,
                max_profit_pct=max_profit_pct
            )

        return ExitResult(
            exited=False,
            max_profit_pct=max_profit_pct
        )

    def check_exit_daily(self, entry_price: float,
                         daily_bar_high: float,
                         daily_bar_low: float,
                         daily_bar_close: float,
                         highest_price: float,
                         atr_pct: float = 0.02) -> ExitResult:
        """
        Check exit using daily bar data (fallback when 5-min data unavailable).
        Supports tiered trailing stop.
        
        Returns:
            ExitResult
        """
        params = self.compute_params(atr_pct)
        stop_price = entry_price * (1 + params['stop_loss'])
        profit_price = entry_price * (1 + params['take_profit'])

        # Update highest price
        max_price = max(highest_price, daily_bar_high)
        current_profit_pct = (daily_bar_close - entry_price) / entry_price
        max_profit_pct = max(0.0, (max_price - entry_price) / entry_price)

        # 1. Hard stop loss
        if daily_bar_low <= stop_price:
            return ExitResult(exited=True, exit_price=stop_price,
                              reason='STOP_LOSS', max_profit_pct=max_profit_pct)

        # 2. Fixed take profit
        if daily_bar_high >= profit_price:
            return ExitResult(exited=True, exit_price=profit_price,
                              reason='TAKE_PROFIT', max_profit_pct=max_profit_pct)

        # 3. Trailing stop
        trailing_trigger_price = entry_price * (1 + params['trailing_trigger'])
        if max_price >= trailing_trigger_price:
            max_profit = max_price - entry_price
            if self.use_tiered_trailing:
                # Determine retracement threshold based on profit tier
                profit_pct = max_profit / entry_price
                threshold = params['trailing_retain']
                for prof_thresh, retr_thresh in self.tiered_thresholds:
                    if profit_pct < prof_thresh:
                        threshold = retr_thresh
                        break
                trailing_stop = max_price * (1 - threshold)
            else:
                trailing_stop = entry_price + max_profit * params['trailing_retain']

            if daily_bar_low <= trailing_stop:
                return ExitResult(exited=True, exit_price=trailing_stop,
                                  reason='TRAILING_STOP', max_profit_pct=max_profit_pct)

        return ExitResult(exited=False, max_profit_pct=max_profit_pct)

    def check_exit_multi_day(self, entry_price: float,
                             min5_bars_by_day: List[List[Bar]],
                             atr_pct: float = 0.02) -> ExitResult:
        """
        Check exit across multiple trading days.

        Args:
            entry_price: Entry price
            min5_bars_by_day: List of 5-min bar lists, one per day [day1, day2, ...]
            atr_pct: ATR percentage

        Returns:
            ExitResult
        """
        total_bars = 0
        highest_price = entry_price

        for day_bars in min5_bars_by_day:
            result = self.check_exit(
                entry_price=entry_price,
                min5_bars=day_bars,
                atr_pct=atr_pct,
                bars_held=total_bars,
                highest_price=highest_price
            )
            total_bars += len(day_bars)
            highest_price = max(highest_price,
                                max(b.high for b in day_bars) if day_bars else highest_price)

            if result.exited:
                return result

        return ExitResult(exited=False)


# ----------------------------------------------------------------------
# Factory for creating dynamic exit managers
# ----------------------------------------------------------------------
def create_exit_manager(signal) -> ExitManager:
    """
    Create an ExitManager from a Signal object.
    Uses signal's atr_pct and dynamic params.
    """
    return ExitManager(
        use_atr=True,
        max_hold_bars=getattr(signal, 'hold_time', 48 * 2),
        use_tiered_trailing=getattr(signal, 'use_tiered_trailing', False),
        tiered_thresholds=getattr(signal, 'tiered_thresholds', None),
    )
