"""
Divergence Detection Engine

Detects bullish/bearish divergence between price and indicator (MACD/RSI).
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
from datetime import datetime
import numpy as np

from data.tdx_parser import Bar
from .indicators import macd, rsi, find_pivots


@dataclass
class DivergenceSignal:
    """A detected divergence signal"""
    type: str                    # 'BULLISH' or 'BEARISH'
    indicator: str               # 'MACD' or 'RSI'
    timeframe: int               # 15, 30, 60 (minutes)
    bar_idx: int                 # Index of confirmation bar (second pivot)
    dt: datetime                 # Timestamp
    price_level: float           # Price at second pivot
    indicator_level: float       # Indicator at second pivot
    strength: float              # 0-1, divergence strength
    neckline_price: float        # Neckline level for pattern
    pivot1_idx: int              # First pivot index
    pivot2_idx: int              # Second pivot index


class DivergenceDetector:
    """
    Detect price-indicator divergence on a single timeframe.
    
    Bullish divergence: Price makes lower low, indicator makes higher low
    Bearish divergence: Price makes higher high, indicator makes lower high
    """
    
    def __init__(self, indicator_type: str = 'macd', pivot_window: int = 3,
                 min_bars_between_pivots: int = 10, match_window: int = 5):
        """
        Args:
            indicator_type: 'macd' or 'rsi'
            pivot_window: Window for price pivot detection (bars)
            min_bars_between_pivots: Minimum bars between two price pivots
            match_window: Window to find indicator extremum near price pivot
        """
        self.indicator_type = indicator_type
        self.pivot_window = pivot_window
        self.min_bars_between_pivots = min_bars_between_pivots
        self.match_window = match_window
    
    def detect(self, bars: List[Bar]) -> List[DivergenceSignal]:
        """
        Detect all divergence signals in the given bars
        
        Args:
            bars: List of Bar objects (must be sorted by time)
        
        Returns:
            List of DivergenceSignal objects
        """
        if len(bars) < 40:
            return []
        
        closes = np.array([b.close for b in bars])
        
        # Compute indicator
        if self.indicator_type == 'macd':
            macd_line, signal_line, histogram = macd(closes)
            indicator = histogram
            valid_start = 35  # EMA26 + EMA9
        elif self.indicator_type == 'rsi':
            indicator = rsi(closes)
            valid_start = 14
        else:
            raise ValueError(f"Unknown indicator: {self.indicator_type}")
        
        # Ensure enough valid data
        if np.isnan(indicator[valid_start:]).all():
            return []
        
        # Find price pivot points
        price_peaks, price_troughs = find_pivots(closes, self.pivot_window)
        
        # Filter pivots to valid range
        price_peaks = [p for p in price_peaks if p >= valid_start]
        price_troughs = [p for p in price_troughs if p >= valid_start]
        
        signals = []
        
        # Bullish divergence: price lower low + indicator higher low
        signals.extend(self._find_bullish_divergence(
            bars, closes, indicator, price_troughs, valid_start))
        
        # Bearish divergence: price higher high + indicator lower high
        signals.extend(self._find_bearish_divergence(
            bars, closes, indicator, price_peaks, valid_start))
        
        return signals
    
    def _find_bullish_divergence(self, bars, closes, indicator,
                                  price_troughs, valid_start) -> List[DivergenceSignal]:
        """Find bullish divergence: price LL, indicator HL"""
        signals = []
        
        for i in range(1, len(price_troughs)):
            p2_idx = price_troughs[i]
            p1_idx = price_troughs[i - 1]
            
            if p2_idx - p1_idx < self.min_bars_between_pivots:
                continue
            
            # Price must make lower low (at least 0.5% lower)
            if closes[p2_idx] >= closes[p1_idx] * 0.995:
                continue
            
            # Find indicator minimum near each price trough
            ind_t1 = self._find_nearby_extremum(p1_idx, indicator, mode='min')
            ind_t2 = self._find_nearby_extremum(p2_idx, indicator, mode='min')
            
            if ind_t1 is None or ind_t2 is None:
                continue
            
            # Indicator must make higher low (divergence!)
            if indicator[ind_t2] <= indicator[ind_t1]:
                continue
            
            # Calculate strength based on divergence magnitude
            price_drop = (closes[p1_idx] - closes[p2_idx]) / closes[p1_idx]
            ind_range = np.nanmax(indicator) - np.nanmin(indicator)
            if ind_range > 0:
                ind_diff = (indicator[ind_t2] - indicator[ind_t1]) / ind_range
            else:
                ind_diff = 0
            strength = min(1.0, max(0.1, price_drop * 10 + ind_diff * 5))
            
            # Neckline = highest close between two troughs
            neckline = float(np.max(closes[p1_idx:p2_idx+1]))
            
            signals.append(DivergenceSignal(
                type='BULLISH',
                indicator=self.indicator_type.upper(),
                timeframe=0,
                bar_idx=p2_idx,
                dt=bars[p2_idx].dt,
                price_level=closes[p2_idx],
                indicator_level=indicator[ind_t2],
                strength=strength,
                neckline_price=neckline,
                pivot1_idx=p1_idx,
                pivot2_idx=p2_idx
            ))
        
        return signals
    
    def _find_bearish_divergence(self, bars, closes, indicator,
                                  price_peaks, valid_start) -> List[DivergenceSignal]:
        """Find bearish divergence: price HH, indicator LH"""
        signals = []
        
        for i in range(1, len(price_peaks)):
            p2_idx = price_peaks[i]
            p1_idx = price_peaks[i - 1]
            
            if p2_idx - p1_idx < self.min_bars_between_pivots:
                continue
            
            # Price must make higher high (at least 0.5% higher)
            if closes[p2_idx] <= closes[p1_idx] * 1.005:
                continue
            
            # Find indicator maximum near each price peak
            ind_p1 = self._find_nearby_extremum(p1_idx, indicator, mode='max')
            ind_p2 = self._find_nearby_extremum(p2_idx, indicator, mode='max')
            
            if ind_p1 is None or ind_p2 is None:
                continue
            
            # Indicator must make lower high (divergence!)
            if indicator[ind_p2] >= indicator[ind_p1]:
                continue
            
            # Calculate strength
            price_rise = (closes[p2_idx] - closes[p1_idx]) / closes[p1_idx]
            ind_range = np.nanmax(indicator) - np.nanmin(indicator)
            if ind_range > 0:
                ind_diff = (indicator[ind_p1] - indicator[ind_p2]) / ind_range
            else:
                ind_diff = 0
            strength = min(1.0, max(0.1, price_rise * 10 + ind_diff * 5))
            
            # Neckline = lowest close between two peaks
            neckline = float(np.min(closes[p1_idx:p2_idx+1]))
            
            signals.append(DivergenceSignal(
                type='BEARISH',
                indicator=self.indicator_type.upper(),
                timeframe=0,
                bar_idx=p2_idx,
                dt=bars[p2_idx].dt,
                price_level=closes[p2_idx],
                indicator_level=indicator[ind_p2],
                strength=strength,
                neckline_price=neckline,
                pivot1_idx=p1_idx,
                pivot2_idx=p2_idx
            ))
        
        return signals
    
    def _find_nearby_extremum(self, center_idx: int, series: np.ndarray, 
                               mode: str = 'min') -> Optional[int]:
        """
        Find the index of minimum or maximum value within window around center_idx
        
        Args:
            center_idx: Center index
            series: Data series
            mode: 'min' or 'max'
            
        Returns:
            Index of extremum, or None if no valid data
        """
        start = max(0, center_idx - self.match_window)
        end = min(len(series), center_idx + self.match_window + 1)
        
        window = series[start:end]
        valid = window[~np.isnan(window)]
        
        if len(valid) == 0:
            return None
        
        if mode == 'min':
            extremum_val = np.min(valid)
        else:
            extremum_val = np.max(valid)
        
        # Find index within window
        for i in range(start, end):
            if not np.isnan(series[i]) and abs(series[i] - extremum_val) < 1e-10:
                return i
        
        return None


class NecklineTracker:
    """
    Track neckline levels and detect breakout/breakdown.
    
    For bullish divergence (W-bottom): neckline = resistance between two lows
    For bearish divergence (M-top): neckline = support between two highs
    """
    
    def __init__(self, confirmation_bars: int = 1):
        """
        Args:
            confirmation_bars: How many consecutive bars needed to confirm breakout
        """
        self.confirmation_bars = confirmation_bars
    
    def check_breakout(self, bars: List[Bar], neckline: float, 
                       from_idx: int, signal_type: str) -> Tuple[bool, int, float]:
        """
        Check if neckline breakout occurred after divergence
        
        Args:
            bars: All bars
            neckline: Neckline price level
            from_idx: Start checking from this bar index
            signal_type: 'BULLISH' or 'BEARISH'
        
        Returns:
            (breakout_occurred, breakout_bar_idx, breakout_price)
        """
        if signal_type == 'BULLISH':
            for i in range(from_idx, len(bars)):
                if bars[i].close > neckline:
                    return True, i, bars[i].close
        else:
            for i in range(from_idx, len(bars)):
                if bars[i].close < neckline:
                    return True, i, bars[i].close
        
        return False, -1, 0.0
