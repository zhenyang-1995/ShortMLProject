"""
Multi-Timeframe Divergence Scanner

Scans 15/30/60-minute timeframes for divergence signals and computes resonance levels.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import date, datetime
from collections import defaultdict

from data.tdx_parser import Bar, to_15min, to_30min, to_60min
from .divergence import DivergenceDetector, DivergenceSignal, NecklineTracker


@dataclass
class MTFDivergenceResult:
    """Multi-timeframe divergence scan result for a single stock on a single day"""
    code: str
    date: date
    bullish_resonance: int = 0      # Number of TFs with bullish divergence (0-3)
    bearish_resonance: int = 0      # Number of TFs with bearish divergence (0-3)
    signals_15m: List[DivergenceSignal] = field(default_factory=list)
    signals_30m: List[DivergenceSignal] = field(default_factory=list)
    signals_60m: List[DivergenceSignal] = field(default_factory=list)
    
    @property
    def max_bullish_strength(self) -> float:
        all_signals = self.signals_15m + self.signals_30m + self.signals_60m
        bull = [s.strength for s in all_signals if s.type == 'BULLISH']
        return max(bull) if bull else 0.0
    
    @property
    def max_bearish_strength(self) -> float:
        all_signals = self.signals_15m + self.signals_30m + self.signals_60m
        bear = [s.strength for s in all_signals if s.type == 'BEARISH']
        return max(bear) if bear else 0.0


class MTFDivergenceScanner:
    """
    Scan multiple timeframes for divergence signals.
    
    Usage:
        scanner = MTFDivergenceScanner(timeframes=[15, 30, 60])
        results = scanner.scan_stock(code, min5_bars, as_of_date)
    """
    
    def __init__(self, timeframes: List[int] = None, indicator_type: str = 'macd'):
        """
        Args:
            timeframes: List of timeframes in minutes, e.g., [15, 30, 60]
            indicator_type: 'macd' or 'rsi'
        """
        self.timeframes = timeframes or [15, 30, 60]
        self.indicator_type = indicator_type
        self.detectors = {}
        for tf in self.timeframes:
            self.detectors[tf] = DivergenceDetector(
                indicator_type=indicator_type,
                pivot_window=3,
                min_bars_between_pivots=10,
                match_window=5
            )
    
    def scan_stock(self, code: str, min5_bars: List[Bar], 
                   as_of_date: Optional[date] = None) -> MTFDivergenceResult:
        """
        Scan a single stock across all timeframes
        
        Args:
            code: Stock code
            min5_bars: 5-minute bars (sorted by time)
            as_of_date: Only count signals up to this date
        
        Returns:
            MTFDivergenceResult
        """
        result = MTFDivergenceResult(code=code, date=as_of_date or date.today())
        
        # Resample to different timeframes
        tf_bars = {}
        if 15 in self.timeframes:
            tf_bars[15] = to_15min(min5_bars)
        if 30 in self.timeframes:
            tf_bars[30] = to_30min(min5_bars)
        if 60 in self.timeframes:
            tf_bars[60] = to_60min(min5_bars)
        
        # Detect divergence on each timeframe
        for tf, bars in tf_bars.items():
            if len(bars) < 40:
                continue
            
            signals = self.detectors[tf].detect(bars)
            
            # Filter by date if specified
            if as_of_date:
                signals = [s for s in signals if s.dt.date() <= as_of_date]
            
            # Set timeframe on signals
            for s in signals:
                s.timeframe = tf
            
            if tf == 15:
                result.signals_15m = signals
            elif tf == 30:
                result.signals_30m = signals
            elif tf == 60:
                result.signals_60m = signals
        
        # Count resonance (signals active in last N bars)
        result.bullish_resonance = self._count_resonance(result, 'BULLISH')
        result.bearish_resonance = self._count_resonance(result, 'BEARISH')
        
        return result
    
    def _count_resonance(self, result: MTFDivergenceResult, signal_type: str) -> int:
        """Count how many timeframes have recent divergence signals"""
        count = 0
        all_signals = result.signals_15m + result.signals_30m + result.signals_60m
        type_signals = [s for s in all_signals if s.type == signal_type]
        
        # Count unique timeframes with signals in last 20 bars (about 1-5 days depending on TF)
        for tf in [15, 30, 60]:
            tf_signals = [s for s in type_signals if s.timeframe == tf]
            if tf_signals:
                # Check if the most recent signal is within last 20 bars of that TF
                latest = max(tf_signals, key=lambda s: s.bar_idx)
                # Get approximate bar count for this TF
                if tf == 15:
                    total_bars = len(result.signals_15m) + 40  # Approximate
                elif tf == 30:
                    total_bars = len(result.signals_30m) + 40
                else:
                    total_bars = len(result.signals_60m) + 40
                
                if total_bars > 0 and latest.bar_idx >= total_bars - 20:
                    count += 1
        
        return count


class DivergenceSignalAggregator:
    """
    Aggregate divergence signals across all stocks for a given trading day.
    Used by the backtest engine to get daily signals.
    """
    
    def __init__(self, scanner: MTFDivergenceScanner):
        self.scanner = scanner
    
    def aggregate(self, all_min5_bars: Dict[str, List[Bar]], 
                  trading_date: date) -> Dict[str, MTFDivergenceResult]:
        """
        Scan all stocks and return divergence results for a given date
        
        Args:
            all_min5_bars: {code: [Bar, ...]} 5-minute bars for all stocks
            trading_date: Date to scan for
        
        Returns:
            {code: MTFDivergenceResult}
        """
        results = {}
        for code, min5_bars in all_min5_bars.items():
            if len(min5_bars) < 200:
                continue
            result = self.scanner.scan_stock(code, min5_bars, trading_date)
            results[code] = result
        return results
