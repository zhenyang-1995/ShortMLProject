"""
Multi-Timeframe Analysis Module

Strategy:
- Daily: Stock selection (candidate pool + ML scoring)
- 60-min: Trend confirmation (only trade with-trend)
- 15-min: Entry timing (pullback entry / breakout)
- 5-min: Exit management (stop/trailing stop)
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from dataclasses import dataclass
from datetime import date, time, timedelta
from typing import List, Optional, Tuple
import numpy as np

from data.tdx_parser import Bar


@dataclass
class TrendState:
    """60-min trend analysis result"""
    direction: str          # 'UP', 'DOWN', 'SIDE'
    strength: float         # 0-1, trend strength
    ema_alignment: bool     # Price above/below EMA
    higher_highs: bool      # Making higher highs
    higher_lows: bool       # Making higher lows


@dataclass
class EntryTiming:
    """15-min entry timing signal"""
    should_enter: bool
    entry_price: float      # Target entry price
    confidence: float       # 0-1
    reason: str             # 'PULLBACK_BOUNCE', 'BREAKOUT', 'EMA_CROSS'


class TrendAnalyzer60M:
    """Analyze 60-minute trend direction and strength"""
    
    def analyze(self, bars_60m: List[Bar]) -> TrendState:
        """
        Analyze trend using 60-min bars.
        Need at least 20 bars (5 days of trading).
        """
        if len(bars_60m) < 20:
            return TrendState('SIDE', 0.0, False, False, False)
        
        closes = np.array([b.close for b in bars_60m])
        highs = np.array([b.high for b in bars_60m])
        lows = np.array([b.low for b in bars_60m])
        
        # EMA12 and EMA26 on 60-min
        ema12 = self._ema(closes, 12)
        ema26 = self._ema(closes, 26)
        
        # Trend alignment: price above both EMAs = uptrend
        price = closes[-1]
        ema_alignment = price > ema12[-1] and ema12[-1] > ema26[-1]
        
        # Higher highs / higher lows (last 4 bars = 1 day)
        recent_highs = highs[-4:]
        recent_lows = lows[-4:]
        higher_highs = recent_highs[-1] > np.mean(recent_highs[:3])
        higher_lows = recent_lows[-1] > np.mean(recent_lows[:3])
        
        # Trend strength: slope of EMA12
        ema_slope = (ema12[-1] - ema12[-5]) / ema12[-5] if ema12[-5] > 0 else 0
        strength = min(1.0, max(0.0, ema_slope * 20))  # Normalize
        
        # Determine direction
        if ema_alignment and higher_lows:
            direction = 'UP'
        elif not ema_alignment and not higher_highs:
            direction = 'DOWN'
        else:
            direction = 'SIDE'
        
        return TrendState(direction, strength, ema_alignment, higher_highs, higher_lows)
    
    @staticmethod
    def _ema(data: np.ndarray, period: int) -> np.ndarray:
        alpha = 2.0 / (period + 1)
        ema = np.zeros_like(data)
        ema[0] = data[0]
        for i in range(1, len(data)):
            ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
        return ema


class EntryFinder15M:
    """Find optimal entry timing on 15-minute chart"""
    
    def find_entry(self, bars_15m: List[Bar], trend: TrendState) -> EntryTiming:
        """
        Find entry signal on 15-min chart.
        Only enters if 60-min trend is UP.
        """
        if trend.direction != 'UP':
            return EntryTiming(False, 0.0, 0.0, 'NO_TREND')
        
        if len(bars_15m) < 16:  # Need at least 4 hours
            return EntryTiming(False, 0.0, 0.0, 'INSUFFICIENT_DATA')
        
        closes = np.array([b.close for b in bars_15m])
        lows = np.array([b.low for b in bars_15m])
        highs = np.array([b.high for b in bars_15m])
        
        # EMA on 15-min
        ema12 = self._ema(closes, 12)
        
        # Pattern 1: Pullback to EMA12 and bounce
        pullback_entry = self._check_pullback_bounce(
            closes, lows, highs, ema12, bars_15m
        )
        if pullback_entry.should_enter:
            return pullback_entry
        
        # Pattern 2: Breakout above recent consolidation
        breakout_entry = self._check_breakout(closes, highs, bars_15m)
        if breakout_entry.should_enter:
            return breakout_entry
        
        return EntryTiming(False, 0.0, 0.0, 'NO_PATTERN')
    
    def _check_pullback_bounce(self, closes, lows, highs, ema12, bars) -> EntryTiming:
        """
        Check for pullback to EMA12 followed by bounce.
        
        Condition:
        - Price was above EMA12
        - Price touched or went below EMA12 (pullback)
        - Latest candle shows bounce (close > open or close near high)
        """
        if len(closes) < 5:
            return EntryTiming(False, 0.0, 0.0, '')
        
        # Check if price was above EMA12 in recent bars
        above_ema = closes[-5:-1] > ema12[-5:-1]
        if not above_ema.any():
            return EntryTiming(False, 0.0, 0.0, '')
        
        # Check if latest bar touched EMA12 (low <= ema12)
        latest_bar = bars[-1]
        ema_val = ema12[-1]
        touched_ema = latest_bar.low <= ema_val * 1.005  # Within 0.5%
        
        # Check bounce: close near high (bullish)
        bullish_bounce = latest_bar.close > latest_bar.open
        close_near_high = (latest_bar.high - latest_bar.close) / (latest_bar.high - latest_bar.low + 0.001) < 0.3
        
        if touched_ema and bullish_bounce and close_near_high:
            confidence = 0.6 + 0.2 * (trend.strength if hasattr(self, 'trend') else 0.5)
            return EntryTiming(
                should_enter=True,
                entry_price=latest_bar.close,
                confidence=min(0.9, confidence),
                reason='PULLBACK_BOUNCE'
            )
        
        return EntryTiming(False, 0.0, 0.0, '')
    
    def _check_breakout(self, closes, highs, bars) -> EntryTiming:
        """
        Check for breakout above recent 4-bar high.
        """
        if len(closes) < 8:
            return EntryTiming(False, 0.0, 0.0, '')
        
        # Recent 4-bar high (1 hour)
        recent_high = np.max(highs[-5:-1])
        
        # Current bar breaks above
        current_high = highs[-1]
        breakout = current_high > recent_high * 1.001  # 0.1% breakout
        
        # Volume confirmation (current bar volume > avg of previous 4)
        if len(bars) >= 5:
            current_vol = bars[-1].vol
            avg_vol = np.mean([b.vol for b in bars[-5:-1]])
            volume_confirmed = current_vol > avg_vol * 1.2
        else:
            volume_confirmed = True
        
        if breakout and volume_confirmed:
            return EntryTiming(
                should_enter=True,
                entry_price=bars[-1].close,
                confidence=0.7,
                reason='BREAKOUT'
            )
        
        return EntryTiming(False, 0.0, 0.0, '')
    
    @staticmethod
    def _ema(data: np.ndarray, period: int) -> np.ndarray:
        alpha = 2.0 / (period + 1)
        ema = np.zeros_like(data)
        ema[0] = data[0]
        for i in range(1, len(data)):
            ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
        return ema


def resample_to_60min(min5_bars: List[Bar]) -> List[Bar]:
    """Resample 5-min bars to 60-min bars"""
    from data.tdx_parser import KLineResampler
    return KLineResampler.resample(min5_bars, 60)


def resample_to_15min(min5_bars: List[Bar]) -> List[Bar]:
    """Resample 5-min bars to 15-min bars"""
    from data.tdx_parser import KLineResampler
    return KLineResampler.resample(min5_bars, 15)


def get_bars_for_date(bars: List[Bar], target_date: date) -> List[Bar]:
    """Filter bars for a specific date"""
    result = []
    for b in bars:
        d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
        if d == target_date:
            result.append(b)
    return result
