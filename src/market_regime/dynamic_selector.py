"""
Dynamic Stock Selector

Selects stocks based on current market regime and extracted signatures.
"""
from dataclasses import dataclass
from typing import List, Dict, Optional
from datetime import date
import numpy as np

from data.tdx_parser import Bar
from backtest.engine import Signal
from .analyzer import MarketRegime, DailyRegime, RegimeFeatures


@dataclass
class RegimeSignature:
    """Winning signature for a specific regime"""
    regime: MarketRegime
    # Feature thresholds (percentiles relative to market)
    min_return_5d: float = 0.0
    min_ma_bull_ratio: float = 0.0
    min_volume_ratio: float = 1.0
    max_volatility: float = 1.0
    min_close_to_high: float = 0.0
    preferred_prefixes: List[str] = None
    
    def __post_init__(self):
        if self.preferred_prefixes is None:
            self.preferred_prefixes = []


class DynamicSelector:
    """
    Dynamic stock selector that adapts to market regime.
    """
    
    def __init__(self):
        # Default signatures for each regime
        self.signatures = {
            MarketRegime.LIMIT_UP_RALLY: RegimeSignature(
                regime=MarketRegime.LIMIT_UP_RALLY,
                min_return_5d=0.15,
                min_volume_ratio=1.5,
                max_volatility=0.05,
                min_close_to_high=0.95,
                preferred_prefixes=['605', '603', '300']
            ),
            MarketRegime.TREND_RALLY: RegimeSignature(
                regime=MarketRegime.TREND_RALLY,
                min_return_5d=0.08,
                min_ma_bull_ratio=0.5,
                min_volume_ratio=1.2,
                max_volatility=0.03,
                preferred_prefixes=['600', '601', '603']
            ),
            MarketRegime.CHOPPY_MARKET: RegimeSignature(
                regime=MarketRegime.CHOPPY_MARKET,
                min_return_5d=-0.05,  # Oversold
                max_volatility=0.04,
                min_volume_ratio=0.8,
                preferred_prefixes=['600', '601']
            ),
        }
    
    def select(self, all_day_bars: Dict[str, List[Bar]], 
               daily_regime: DailyRegime,
               trading_date: date,
               top_n: int = 10) -> List[Signal]:
        """
        Select stocks based on current regime
        
        Args:
            all_day_bars: All stock daily bars
            daily_regime: Current regime analysis
            trading_date: Date to select for
            top_n: Number of candidates to return
        
        Returns:
            List of Signal objects
        """
        if daily_regime.regime == MarketRegime.WEAK_MARKET:
            return []  # Stay in cash during weak market
        
        if daily_regime.regime == MarketRegime.UNKNOWN:
            return []
        
        signature = self.signatures.get(daily_regime.regime)
        if signature is None:
            return []
        
        # Score all stocks
        scored = []
        for code, bars in all_day_bars.items():
            score = self._score_stock(code, bars, trading_date, signature, daily_regime)
            if score > 0:
                scored.append((code, score))
        
        # Sort by score
        scored.sort(key=lambda x: x[1], reverse=True)
        
        # Build signals for top N
        signals = []
        for code, score in scored[:top_n]:
            signal = self._build_signal(code, all_day_bars, trading_date, score)
            if signal:
                signals.append(signal)
        
        return signals
    
    def _score_stock(self, code: str, bars: List[Bar], trading_date: date,
                      signature: RegimeSignature, regime: DailyRegime) -> float:
        """Score a single stock against the regime signature"""
        # Find index
        idx = -1
        for i, b in enumerate(bars):
            bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if bd == trading_date:
                idx = i
                break
        
        if idx < 5 or idx >= len(bars):
            return 0.0
        
        score = 0.0
        current_close = bars[idx].close
        
        # 5-day return
        ret_5d = (current_close - bars[idx-5].close) / bars[idx-5].close
        
        if regime.regime == MarketRegime.LIMIT_UP_RALLY:
            # For limit-up rally: look for stocks with strong momentum + high volume
            if ret_5d < signature.min_return_5d * 0.5:  # At least half the threshold
                return 0.0
            score += min(30, ret_5d * 100)
            
            # Volume ratio
            recent_vol = np.mean([b.vol for b in bars[idx-4:idx+1]])
            avg_vol_20 = np.mean([b.vol for b in bars[idx-19:idx+1]])
            vol_ratio = recent_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
            if vol_ratio >= signature.min_volume_ratio:
                score += min(20, (vol_ratio - 1) * 20)
            
            # Close strength
            close_to_high = current_close / bars[idx].high if bars[idx].high > 0 else 1.0
            score += close_to_high * 10
            
            # Limit-up count in last 5 days
            limit_up_threshold = 0.20 if code.startswith('688') else 0.10
            limit_up_count = 0
            for i in range(max(1, idx-4), idx+1):
                day_ret = (bars[i].close - bars[i-1].close) / bars[i-1].close
                if day_ret >= limit_up_threshold * 0.99:
                    limit_up_count += 1
            score += limit_up_count * 15
            
            # Prefix preference
            if any(code.startswith(p) for p in signature.preferred_prefixes):
                score += 10
            
            # Small cap preference (proxy: lower amount)
            avg_amount = np.mean([b.amount for b in bars[idx-4:idx+1]])
            market_median_amount = regime.top200_features.avg_amount * 0.5
            if avg_amount < market_median_amount:
                score += 10
        
        elif regime.regime == MarketRegime.TREND_RALLY:
            # For trend rally: look for consistent uptrend + MA alignment
            if ret_5d < 0:
                return 0.0
            score += min(25, ret_5d * 80)
            
            # MA alignment
            closes = np.array([b.close for b in bars[idx-19:idx+1]])
            ma5 = np.mean(closes[-5:])
            ma10 = np.mean(closes[-10:])
            ma20 = np.mean(closes)
            if current_close > ma5 > ma10 > ma20:
                score += 30
            elif current_close > ma5 > ma10:
                score += 15
            elif current_close > ma5:
                score += 5
            
            # Volume confirmation
            recent_vol = np.mean([b.vol for b in bars[idx-4:idx+1]])
            avg_vol_20 = np.mean([b.vol for b in bars[idx-19:idx+1]])
            vol_ratio = recent_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
            if vol_ratio >= 1.0:
                score += min(15, (vol_ratio - 1) * 15)
            
            # Low volatility (stable trend)
            volatility = np.std([b.close for b in bars[idx-9:idx+1]]) / current_close
            if volatility < 0.03:
                score += 15
            
            # Prefix preference
            if any(code.startswith(p) for p in signature.preferred_prefixes):
                score += 5
        
        elif regime.regime == MarketRegime.CHOPPY_MARKET:
            # For choppy market: look for oversold reversal candidates
            if ret_5d > 0.05:  # Not too strong (already moved)
                return 0.0
            
            # Oversold score (lower return = higher score, but not too low)
            if -0.20 < ret_5d < -0.05:
                score += abs(ret_5d) * 100
            
            # Volume contraction (capitulation)
            recent_vol = np.mean([b.vol for b in bars[idx-4:idx+1]])
            avg_vol_20 = np.mean([b.vol for b in bars[idx-19:idx+1]])
            vol_ratio = recent_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
            if vol_ratio < 0.8:
                score += 15  # Volume drying up
            elif vol_ratio > 1.5:
                score += 10  # High volume bounce
            
            # Support level (price near recent low)
            if idx >= 9:
                recent_low = min(b.low for b in bars[idx-9:idx+1])
                if current_close < recent_low * 1.03:
                    score += 15
            
            # Prefix preference
            if any(code.startswith(p) for p in signature.preferred_prefixes):
                score += 5
        
        return score
    
    def _build_signal(self, code: str, all_day_bars: Dict[str, List[Bar]],
                      trading_date: date, score: float) -> Optional[Signal]:
        """Build a Signal object for a selected stock"""
        bars = all_day_bars.get(code)
        if not bars:
            return None
        
        # Find trading_date and next day
        idx = -1
        for i, b in enumerate(bars):
            bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if bd == trading_date:
                idx = i
                break
        
        if idx < 0 or idx + 1 >= len(bars):
            return None
        
        next_day = bars[idx + 1].dt.date() if hasattr(bars[idx + 1].dt, 'date') else bars[idx + 1].dt
        
        # ATR-based stops
        atr_window = bars[max(0, idx-19):idx+1]
        trs = []
        for i in range(1, len(atr_window)):
            prev_close = atr_window[i-1].close
            tr = max(atr_window[i].high - atr_window[i].low,
                     abs(atr_window[i].high - prev_close),
                     abs(atr_window[i].low - prev_close))
            trs.append(tr)
        avg_tr = np.mean(trs) if trs else bars[idx].close * 0.02
        atr_pct = avg_tr / bars[idx].close if bars[idx].close > 0 else 0.02
        
        return Signal(
            code=code,
            date=trading_date,
            buy_date=next_day,
            score=score,
            buy_zone=(-0.01, 0.04),
            stop_loss=-1.5 * atr_pct,
            take_profit=3.0 * atr_pct,
            hold_time=48 * 5,  # 5 days
            confidence=min(1.0, score / 100),
            atr_pct=atr_pct,
            mode=''
        )
