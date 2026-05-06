"""
Label Builder - Supervised Learning Labels Based on 5-Min Exit Rules

Generates labels by simulating actual trades with multi-layer exit rules:
- Entry: T+1 opening price
- Exit: First trigger of stop-loss / take-profit / trailing-stop / time-exit
- Label: 1 if actual_return >= +2%, else 0

T+1 constraint enforced: cannot sell on entry day.
"""

from dataclasses import dataclass
from datetime import date, datetime
from typing import List, Optional, Dict

from data.tdx_parser import Bar
from backtest.exit_manager import ExitManager


@dataclass
class LabelResult:
    """Label computation result"""
    code: str
    entry_date: date            # T+1 buy date
    label: int                  # 1 = profit >= 2%, 0 = otherwise
    actual_return: float        # Net return after costs
    gross_return: float         # Gross return before costs
    exit_date: Optional[date]   # Exit date (None if held to end)
    exit_reason: str            # STOP_LOSS / TAKE_PROFIT / TRAILING_STOP / TIME_EXIT / HOLD
    exit_price: float           # Exit execution price
    entry_price: float          # Entry execution price
    hold_bars: int              # 5-min bars held
    max_profit_pct: float       # Max unrealized profit during hold
    max_loss_pct: float         # Max unrealized loss during hold


class LabelBuilder:
    """
    Build supervised learning labels by simulating forward price paths
    with realistic exit rules.
    """

    # Cost assumptions (same as backtest engine)
    COMMISSION = 0.0003       # Buy + sell
    SLIPPAGE = 0.001          # Both sides
    STAMP_TAX = 0.001         # Sell only

    # Time exit: max hold days (configurable)
    DEFAULT_MAX_HOLD_DAYS = 2

    def __init__(self, profit_threshold: float = 0.02,
                 max_hold_days: int = None,
                 use_simple_label: bool = False):
        """
        Args:
            profit_threshold: Minimum return for positive label (default +2%)
            max_hold_days: Max holding days (default 2)
            use_simple_label: If True, use fixed-hold-period return instead of ExitManager
        """
        self.profit_threshold = profit_threshold
        self.max_hold_days = max_hold_days or self.DEFAULT_MAX_HOLD_DAYS
        self.use_simple_label = use_simple_label
        self.exit_mgr = ExitManager(use_atr=True)

    def compute_label(self, code: str,
                      day_bars: List[Bar],
                      min5_bars: List[Bar],
                      signal_date: date,       # T-day (signal generation)
                      atr_pct: float = 0.02) -> Optional[LabelResult]:
        """
        Compute label for a signal generated on signal_date.

        Args:
            code: Stock code
            day_bars: Daily bars (sorted)
            min5_bars: 5-min bars (sorted, multi-day)
            signal_date: T-day (signal generated at close)
            atr_pct: ATR percentage for dynamic exit sizing

        Returns:
            LabelResult or None if data insufficient
        """
        # Find T-day and T+1 day bars
        t_idx = self._find_bar_idx(day_bars, signal_date)
        if t_idx is None or t_idx + 1 >= len(day_bars):
            return None

        if self.use_simple_label:
            return self._compute_simple_label(code, day_bars, signal_date)

        t_bar = day_bars[t_idx]
        t1_bar = day_bars[t_idx + 1]  # T+1: entry day

        # Entry price = T+1 open with slippage
        entry_price = t1_bar.open * (1 + self.SLIPPAGE)

        # Build trading day calendar
        trading_days = []
        for b in day_bars:
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            trading_days.append(d)

        # Find entry_date index in trading calendar
        entry_date = t1_bar.dt.date() if hasattr(t1_bar.dt, 'date') else t1_bar.dt
        try:
            entry_idx = trading_days.index(entry_date)
        except ValueError:
            return None

        # Simulate holding with exit rules
        # T+1 cannot sell (T+1 rule)
        exit_result = self._simulate_exit(
            entry_price=entry_price,
            entry_idx=entry_idx,
            trading_days=trading_days,
            day_bars=day_bars,
            min5_bars=min5_bars,
            atr_pct=atr_pct
        )

        if exit_result is None:
            return None

        exit_price, exit_date, exit_reason, hold_bars, max_profit, max_loss = exit_result

        # Calculate returns
        gross_return = (exit_price - entry_price) / entry_price

        # Costs: buy commission + sell commission + sell stamp tax + both slippage
        buy_cost = self.COMMISSION
        sell_cost = self.COMMISSION + self.STAMP_TAX
        total_cost_pct = buy_cost + sell_cost + self.SLIPPAGE * 2
        actual_return = gross_return - total_cost_pct

        label = 1 if actual_return >= self.profit_threshold else 0

        return LabelResult(
            code=code,
            entry_date=entry_date,
            label=label,
            actual_return=actual_return,
            gross_return=gross_return,
            exit_date=exit_date,
            exit_reason=exit_reason,
            exit_price=exit_price,
            entry_price=entry_price,
            hold_bars=hold_bars,
            max_profit_pct=max_profit,
            max_loss_pct=max_loss
        )

    def _simulate_exit(self, entry_price: float, entry_idx: int,
                       trading_days: List[date],
                       day_bars: List[Bar],
                       min5_bars: List[Bar],
                       atr_pct: float) -> Optional[tuple]:
        """
        Simulate holding and find exit point.

        Returns:
            (exit_price, exit_date, exit_reason, hold_bars, max_profit, max_loss)
        """
        highest_price = entry_price
        total_bars = 0
        max_profit = 0.0
        max_loss = 0.0

        # Start checking from T+2 (entry_idx + 1) due to T+1 constraint
        for day_offset in range(1, self.max_hold_days + 1):
            check_idx = entry_idx + day_offset
            if check_idx >= len(trading_days):
                break

            check_date = trading_days[check_idx]

            # Get 5-min bars for this day
            day_min5 = [b for b in min5_bars if b.dt.date() == check_date]

            if day_min5:
                # Use 5-minute bar-by-bar exit
                result = self.exit_mgr.check_exit(
                    entry_price=entry_price,
                    min5_bars=day_min5,
                    atr_pct=atr_pct,
                    bars_held=total_bars,
                    highest_price=highest_price
                )

                # Update tracking
                for b in day_min5:
                    highest_price = max(highest_price, b.high)
                    profit = (b.high - entry_price) / entry_price
                    loss = (b.low - entry_price) / entry_price
                    max_profit = max(max_profit, profit)
                    max_loss = min(max_loss, loss)

                total_bars += len(day_min5)

                if result.exited:
                    # Apply sell slippage
                    exec_price = result.exit_price * (1 - self.SLIPPAGE)
                    return (exec_price, check_date, result.reason,
                            total_bars, max_profit, max_loss)
            else:
                # Fallback to daily bar
                day_bar = day_bars[check_idx]
                highest_price = max(highest_price, day_bar.high)
                profit = (day_bar.high - entry_price) / entry_price
                loss = (day_bar.low - entry_price) / entry_price
                max_profit = max(max_profit, profit)
                max_loss = min(max_loss, loss)
                total_bars += 48  # Approximate

                params = self.exit_mgr.compute_params(atr_pct)
                stop = entry_price * (1 + params['stop_loss'])
                profit_target = entry_price * (1 + params['take_profit'])

                if day_bar.low <= stop:
                    return (stop * (1 - self.SLIPPAGE), check_date, 'STOP_LOSS',
                            total_bars, max_profit, max_loss)
                if day_bar.high >= profit_target:
                    return (profit_target * (1 - self.SLIPPAGE), check_date, 'TAKE_PROFIT',
                            total_bars, max_profit, max_loss)

        # Time exit: sell at last available day's close
        last_idx = min(entry_idx + self.max_hold_days, len(day_bars) - 1)
        last_bar = day_bars[last_idx]
        exit_price = last_bar.close * (1 - self.SLIPPAGE)
        exit_date = last_bar.dt.date() if hasattr(last_bar.dt, 'date') else last_bar.dt

        # Update max P&L using last day's bar
        profit = (last_bar.high - entry_price) / entry_price
        loss = (last_bar.low - entry_price) / entry_price
        max_profit = max(max_profit, profit)
        max_loss = min(max_loss, loss)

        return (exit_price, exit_date, 'TIME_EXIT',
                total_bars, max_profit, max_loss)

    def _compute_simple_label(self, code: str, day_bars: List[Bar],
                               signal_date: date) -> Optional[LabelResult]:
        """
        Step 3: 简化标签——固定持有期收益率，去除ExitManager路径依赖
        T+1开盘买入，持有max_hold_days天后收盘卖出
        """
        t_idx = self._find_bar_idx(day_bars, signal_date)
        if t_idx is None or t_idx + self.max_hold_days + 1 >= len(day_bars):
            return None

        t1_bar = day_bars[t_idx + 1]  # T+1: entry day
        exit_bar = day_bars[t_idx + 1 + self.max_hold_days]  # T+1+N: exit day

        entry_price = t1_bar.open * (1 + self.SLIPPAGE)
        exit_price = exit_bar.close * (1 - self.SLIPPAGE)

        gross_return = (exit_price - entry_price) / entry_price
        total_cost_pct = self.COMMISSION * 2 + self.STAMP_TAX + self.SLIPPAGE * 2
        actual_return = gross_return - total_cost_pct

        label = 1 if actual_return >= self.profit_threshold else 0

        # 计算持有期内最大盈亏（用日线）
        max_profit = 0.0
        max_loss = 0.0
        for i in range(t_idx + 1, t_idx + 1 + self.max_hold_days + 1):
            if i < len(day_bars):
                profit = (day_bars[i].high - entry_price) / entry_price
                loss = (day_bars[i].low - entry_price) / entry_price
                max_profit = max(max_profit, profit)
                max_loss = min(max_loss, loss)

        return LabelResult(
            code=code,
            entry_date=t1_bar.dt.date() if hasattr(t1_bar.dt, 'date') else t1_bar.dt,
            label=label,
            actual_return=actual_return,
            gross_return=gross_return,
            exit_date=exit_bar.dt.date() if hasattr(exit_bar.dt, 'date') else exit_bar.dt,
            exit_reason='SIMPLE_HOLD',
            exit_price=exit_price,
            entry_price=entry_price,
            hold_bars=0,
            max_profit_pct=max_profit,
            max_loss_pct=max_loss
        )

    def _find_bar_idx(self, bars: List[Bar], target_date: date) -> Optional[int]:
        """Find index of bar for target date"""
        for i, b in enumerate(bars):
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d == target_date:
                return i
        return None


# ----------------------------------------------------------------------
# Batch label generation
# ----------------------------------------------------------------------
def generate_labels_for_stock(code: str, day_bars: List[Bar],
                              min5_bars: List[Bar],
                              signal_dates: List[date],
                              atr_pct: float = 0.02) -> List[LabelResult]:
    """
    Generate labels for multiple signal dates.

    Args:
        code: Stock code
        day_bars: Daily bars
        min5_bars: 5-min bars
        signal_dates: List of T-days (signal generation dates)
        atr_pct: ATR percentage

    Returns:
        List of LabelResult
    """
    builder = LabelBuilder()
    results = []

    for d in signal_dates:
        lr = builder.compute_label(code, day_bars, min5_bars, d, atr_pct)
        if lr:
            results.append(lr)

    return results


def label_statistics(labels: List[LabelResult]) -> Dict:
    """Compute label distribution statistics"""
    if not labels:
        return {}

    n = len(labels)
    pos = sum(1 for l in labels if l.label == 1)
    neg = n - pos

    pos_returns = [l.actual_return for l in labels if l.label == 1]
    neg_returns = [l.actual_return for l in labels if l.label == 0]

    avg_pos = sum(pos_returns) / len(pos_returns) if pos_returns else 0
    avg_neg = sum(neg_returns) / len(neg_returns) if neg_returns else 0

    # Exit reason distribution
    reasons = {}
    for l in labels:
        reasons[l.exit_reason] = reasons.get(l.exit_reason, 0) + 1

    return {
        'total': n,
        'positive': pos,
        'negative': neg,
        'positive_pct': pos / n * 100,
        'avg_positive_return': avg_pos,
        'avg_negative_return': avg_neg,
        'profit_loss_ratio': abs(avg_pos / avg_neg) if avg_neg != 0 else 0,
        'exit_reasons': reasons,
    }
