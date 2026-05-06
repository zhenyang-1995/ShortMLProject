"""
Market Sentiment Timing System
Sentiment timing based on daily market statistics

Reference: Document Chapter 5
"""

from dataclasses import dataclass
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import struct
from pathlib import Path


@dataclass
class DailyMarketStats:
    """Daily market statistics"""
    date: date
    
    # Basic stats
    total_stocks: int = 0          # Total trading stocks
    up_stocks: int = 0             # Stocks up >0%
    down_stocks: int = 0           # Stocks down <0%
    limit_up: int = 0              # Limit-up count (>=9.9%)
    limit_down: int = 0            # Limit-down count (<=-9.9%)
    up_5pct: int = 0               # Stocks up >5%
    down_5pct: int = 0             # Stocks down >5%
    
    # Broken limit-up stats
    broken_limit_up: int = 0       # Broken limit-up count
    limit_up_open: int = 0         # Limit-up at open count
    
    # Consecutive limit-up stats
    max_consecutive: int = 0       # Max consecutive limit-up days
    consecutive_count: int = 0     # Stocks with consecutive limit-up
    
    # Previous limit-up performance
    prev_limit_up_perf: float = 0.0  # Avg performance of yesterday's limit-ups
    prev_limit_up_count: int = 0     # Count of yesterday's limit-ups
    
    # Index
    index_change: float = 0.0      # SSE index change


@dataclass  
class SentimentSignal:
    """Sentiment timing signal"""
    date: date
    regime: str                    # Market regime: fermentation/climax/repair/decline/ice/empty
    score: float                   # Sentiment score (0-100)
    can_trade: bool                # Whether trading is allowed
    reason: str                    # Reason for judgment


class SentimentAnalyzer:
    """Market sentiment analyzer"""
    
    def __init__(self, data_root: Path):
        self.data_root = data_root
        self.market_stats_cache: Dict[date, DailyMarketStats] = {}
        self.index_bars_cache: List = []
        
    # ------------------------------------------------------------------
    # Basic statistics calculation
    # ------------------------------------------------------------------
    def calc_daily_stats(self, target_date: date, all_day_bars: Dict[str, List]) -> DailyMarketStats:
        """
        Calculate daily market statistics
        
        Args:
            target_date: Target date
            all_day_bars: {code: [Bar, ...]} All stocks' daily bars
        
        Returns:
            DailyMarketStats
        """
        stats = DailyMarketStats(date=target_date)
        prev_limit_up_bars = []
        
        prev_date = self._get_prev_trading_day(target_date, all_day_bars)
        
        for code, bars in all_day_bars.items():
            today_bar = self._find_bar(bars, target_date)
            if today_bar is None:
                continue
            
            prev_bar = self._find_bar(bars, prev_date) if prev_date else None
            
            stats.total_stocks += 1
            prev_close = prev_bar.close if prev_bar else today_bar.open
            change = (today_bar.close - prev_close) / prev_close
            
            limit_pct = self._get_limit_pct(code)
            
            if change >= limit_pct - 0.001:  # Limit-up
                stats.limit_up += 1
                if today_bar.high == today_bar.close:  # Sealed limit-up
                    stats.limit_up_open += 1
                else:  # Touched but not sealed = broken
                    stats.broken_limit_up += 1
            elif change <= -limit_pct + 0.001:  # Limit-down
                stats.limit_down += 1
            
            if change > 0:
                stats.up_stocks += 1
            elif change < 0:
                stats.down_stocks += 1
            
            if change >= 0.05:
                stats.up_5pct += 1
            elif change <= -0.05:
                stats.down_5pct += 1
            
            # Previous limit-up performance
            if prev_bar and prev_date:
                prev_prev_close = self._get_prev_close(bars, prev_date)
                prev_change = (prev_bar.close - prev_prev_close) / prev_prev_close
                if prev_change >= limit_pct - 0.001:
                    today_perf = (today_bar.close - prev_close) / prev_close
                    prev_limit_up_bars.append(today_perf)
        
        if prev_limit_up_bars:
            stats.prev_limit_up_perf = sum(prev_limit_up_bars) / len(prev_limit_up_bars)
            stats.prev_limit_up_count = len(prev_limit_up_bars)
        
        stats.max_consecutive = self._calc_max_consecutive_limit_up(target_date, all_day_bars)
        
        return stats
    
    # ------------------------------------------------------------------
    # Regime classification
    # ------------------------------------------------------------------
    def classify_regime(self, stats: DailyMarketStats, 
                        recent_stats: List[DailyMarketStats]) -> SentimentSignal:
        """
        Classify market regime
        
        Reference: Document Section 5.2 - 6-stage sentiment classification
        """
        date = stats.date
        
        recent_limit_up = [s.limit_up for s in recent_stats[-5:]]
        avg_limit_up = sum(recent_limit_up) / max(1, len(recent_limit_up))
        
        recent_broken = [s.broken_limit_up for s in recent_stats[-5:]]
        avg_broken = sum(recent_broken) / max(1, len(recent_broken))
        broken_rate = stats.broken_limit_up / max(1, stats.limit_up + stats.broken_limit_up)
        
        promotion_rate = 0.0
        if len(recent_stats) >= 2:
            yesterday = recent_stats[-1]
            if yesterday.prev_limit_up_count > 0:
                today_continued = stats.limit_up
                promotion_rate = today_continued / max(1, yesterday.prev_limit_up_count)
        
        # Ice period: 2 consecutive days limit-up < 30 + poor performance
        if (stats.limit_up < 30 and len(recent_stats) >= 2 and 
            recent_stats[-1].limit_up < 30):
            if stats.prev_limit_up_perf < -0.02:
                return SentimentSignal(
                    date=date, regime='ice', score=10,
                    can_trade=False,
                    reason='Limit-up <30 for 2 days + prev limit-ups down %.1f%%' % (stats.prev_limit_up_perf*100)
                )
        
        # Decline period: decreasing limit-up + broken rate > 40%
        if len(recent_stats) >= 3:
            decreasing = (recent_stats[-3].limit_up > recent_stats[-2].limit_up > stats.limit_up)
            if decreasing and broken_rate > 0.40:
                return SentimentSignal(
                    date=date, regime='decline', score=25,
                    can_trade=False,
                    reason='Limit-up decreasing 3 days + broken rate %.0f%%' % (broken_rate*100)
                )
        
        # Climax period: limit-up > 100 + broken rate < 20% + good promotion
        if (stats.limit_up > 100 and broken_rate < 0.20 and 
            stats.prev_limit_up_perf > 0.03):
            return SentimentSignal(
                date=date, regime='climax', score=90,
                can_trade=True,
                reason='Limit-up %d + broken rate %.0f%% + good promotion' % (stats.limit_up, broken_rate*100)
            )
        
        # Fermentation period: limit-up 25-100 + broken rate < 30% + increasing
        if (25 <= stats.limit_up <= 100 and broken_rate < 0.30):
            if len(recent_stats) >= 2 and stats.limit_up >= recent_stats[-1].limit_up:
                return SentimentSignal(
                    date=date, regime='fermentation', score=70,
                    can_trade=True,
                    reason='Limit-up %d (increasing) + broken rate %.0f%%' % (stats.limit_up, broken_rate*100)
                )
        
        # Warm period: moderate limit-up but strong sealing + good promotion
        if (15 <= stats.limit_up < 50 and broken_rate < 0.15 and promotion_rate > 0.40):
            return SentimentSignal(
                date=date, regime='warm', score=60,
                can_trade=True,
                reason='Limit-up %d sealed (broken %.0f%%) + promotion %.0f%%' % (
                    stats.limit_up, broken_rate*100, promotion_rate*100)
            )
        
        # Repair period: recovery from ice/decline
        if len(recent_stats) >= 2:
            was_low = recent_stats[-2].limit_up < 40
            now_recovering = stats.limit_up > recent_stats[-1].limit_up
            if was_low and now_recovering and stats.limit_up >= 25:
                return SentimentSignal(
                    date=date, regime='repair', score=50,
                    can_trade=True,
                    reason='Recovering from low: limit-up %d (rising)' % stats.limit_up
                )
        
        # Default: empty
        return SentimentSignal(
            date=date, regime='empty', score=30,
            can_trade=False,
            reason='Limit-up %d broken rate %.0f%% promotion %.0f%%' % (
                stats.limit_up, broken_rate*100, promotion_rate*100)
        )
    
    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    def _get_limit_pct(self, code: str) -> float:
        """Get limit-up/down percentage"""
        if code.startswith('8'):
            return 0.30
        if code.startswith('300') or code.startswith('688'):
            return 0.20
        if code.startswith('st') or code.startswith('*st'):
            return 0.05
        return 0.10
    
    def _find_bar(self, bars, target_date: date):
        """Find bar for specific date"""
        for b in bars:
            if b.dt.date() == target_date:
                return b
        return None
    
    def _get_prev_close(self, bars, target_date: date) -> float:
        """Get previous day's close price"""
        for i, b in enumerate(bars):
            if b.dt.date() == target_date and i > 0:
                return bars[i-1].close
        return bars[0].open if bars else 1.0
    
    def _get_prev_trading_day(self, target_date: date, all_day_bars: Dict) -> Optional[date]:
        """Get previous trading day"""
        for bars in all_day_bars.values():
            for i, b in enumerate(bars):
                if b.dt.date() == target_date and i > 0:
                    return bars[i-1].dt.date()
        return None
    
    def _calc_max_consecutive_limit_up(self, target_date: date, all_day_bars: Dict) -> int:
        """Calculate max consecutive limit-up days"""
        max_height = 0
        for code, bars in all_day_bars.items():
            idx = None
            for i, b in enumerate(bars):
                if b.dt.date() == target_date:
                    idx = i
                    break
            if idx is None or idx == 0:
                continue
            
            limit_pct = self._get_limit_pct(code)
            consecutive = 0
            for i in range(idx, -1, -1):
                b = bars[i]
                prev_c = self._get_prev_close(bars, b.dt.date())
                change = (b.close - prev_c) / prev_c
                if change >= limit_pct - 0.001:
                    consecutive += 1
                else:
                    break
            
            max_height = max(max_height, consecutive)
        
        return max_height
