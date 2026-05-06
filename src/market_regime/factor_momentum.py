"""
Factor Momentum Model

Daily process:
1. Compute factor exposures for all stocks
2. Analyze Top200 vs Bottom200 to find which factors are currently effective
3. Build dynamic scoring function with factor weights
4. Select top-scoring stocks
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import date
from collections import defaultdict
import numpy as np

from data.tdx_parser import Bar
from backtest.engine import Signal


@dataclass
class FactorExposure:
    """Factor exposures for a single stock on a single day"""
    code: str
    return_5d: float = 0.0          # 5-day momentum
    return_20d: float = 0.0         # 20-day momentum
    ma_bull_score: float = 0.0      # MA alignment (0-3)
    volume_ratio: float = 1.0       # Volume vs 20d avg
    close_strength: float = 1.0     # Close/High ratio
    volatility: float = 0.0         # ATR/Close (lower = better for trend)
    amount_percentile: float = 0.5  # Amount percentile (0=small, 1=large)
    limit_up_score: float = 0.0     # Limit-up count in last 5 days
    reversal_score: float = 0.0     # (RSI oversold or price near low)


@dataclass
class FactorWeights:
    """Dynamic factor weights for a given day"""
    date: date
    weights: Dict[str, float] = field(default_factory=dict)
    ic_values: Dict[str, float] = field(default_factory=dict)
    
    def score(self, exposure: FactorExposure) -> float:
        """Compute weighted score for a stock"""
        score = 0.0
        
        # Momentum factors
        score += self.weights.get('return_5d', 0) * exposure.return_5d * 100
        score += self.weights.get('return_20d', 0) * exposure.return_20d * 50
        
        # Trend factor
        score += self.weights.get('ma_bull', 0) * exposure.ma_bull_score * 10
        
        # Volume factor
        score += self.weights.get('volume', 0) * (exposure.volume_ratio - 1) * 10
        
        # Strength factor
        score += self.weights.get('strength', 0) * (exposure.close_strength - 0.9) * 50
        
        # Low volatility (trend preference)
        score += self.weights.get('low_vol', 0) * (0.05 - exposure.volatility) * 100
        
        # Size factor (small cap)
        score += self.weights.get('small_cap', 0) * (0.5 - exposure.amount_percentile) * 20
        
        # Limit-up factor
        score += self.weights.get('limit_up', 0) * exposure.limit_up_score * 15
        
        # Reversal factor (for choppy markets)
        score += self.weights.get('reversal', 0) * exposure.reversal_score * 10
        
        return score


class FactorMomentumEngine:
    """
    Factor Momentum Engine: daily factor IC analysis + dynamic weighting
    """
    
    def __init__(self, top_n: int = 200, lookback_days: int = 5,
                 min_ic_threshold: float = 0.05):
        """
        Args:
            top_n: Number of top/bottom stocks to analyze
            lookback_days: Return lookback window
            min_ic_threshold: Minimum IC for a factor to get positive weight
        """
        self.top_n = top_n
        self.lookback_days = lookback_days
        self.min_ic_threshold = min_ic_threshold
    
    def compute_exposures(self, all_day_bars: Dict[str, List[Bar]], 
                          trading_date: date) -> Dict[str, FactorExposure]:
        """
        Compute factor exposures for all stocks on a given day
        
        Returns:
            {code: FactorExposure}
        """
        exposures = {}
        all_amounts = []
        
        # First pass: compute all raw values
        raw_values = {}
        for code, bars in all_day_bars.items():
            idx = self._find_index(bars, trading_date)
            if idx < 20:
                continue
            
            current = bars[idx]
            
            # 5-day return
            ret_5d = (current.close - bars[idx-5].close) / bars[idx-5].close
            
            # 20-day return
            ret_20d = (current.close - bars[idx-20].close) / bars[idx-20].close
            
            # MA alignment
            closes = [b.close for b in bars[idx-19:idx+1]]
            ma5 = np.mean(closes[-5:])
            ma10 = np.mean(closes[-10:])
            ma20 = np.mean(closes)
            ma_bull = 0
            if current.close > ma5: ma_bull += 1
            if ma5 > ma10: ma_bull += 1
            if ma10 > ma20: ma_bull += 1
            
            # Volume ratio
            recent_vol = np.mean([b.vol for b in bars[idx-4:idx+1]])
            avg_vol = np.mean([b.vol for b in bars[idx-19:idx+1]])
            vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1.0
            
            # Close strength
            close_strength = current.close / current.high if current.high > 0 else 1.0
            
            # Volatility
            trs = []
            for i in range(max(1, idx-9), idx+1):
                prev = bars[i-1].close
                tr = max(bars[i].high - bars[i].low,
                         abs(bars[i].high - prev),
                         abs(bars[i].low - prev))
                trs.append(tr)
            avg_tr = np.mean(trs) if trs else current.close * 0.02
            volatility = avg_tr / current.close if current.close > 0 else 0.02
            
            # Amount (for percentile)
            avg_amount = np.mean([b.amount for b in bars[idx-4:idx+1]])
            all_amounts.append(avg_amount)
            
            # Limit-up score
            limit_threshold = 0.20 if (code.startswith('688') or code.startswith('300')) else 0.10
            limit_up_score = 0
            for i in range(max(1, idx-4), idx+1):
                day_ret = (bars[i].close - bars[i-1].close) / bars[i-1].close
                if day_ret >= limit_threshold * 0.99:
                    limit_up_score += 1
            
            # Reversal score (oversold: price near 10-day low + low RSI proxy)
            recent_low = min(b.low for b in bars[max(0, idx-9):idx+1])
            recent_high = max(b.high for b in bars[max(0, idx-9):idx+1])
            price_range = recent_high - recent_low
            reversal_score = 0
            if price_range > 0:
                # Price near low = oversold
                oversold = (recent_high - current.close) / price_range
                # Also check if 5d return is negative
                if ret_5d < 0:
                    reversal_score = oversold + abs(ret_5d)
            
            raw_values[code] = {
                'ret_5d': ret_5d, 'ret_20d': ret_20d, 'ma_bull': ma_bull,
                'vol_ratio': vol_ratio, 'close_strength': close_strength,
                'volatility': volatility, 'avg_amount': avg_amount,
                'limit_up_score': limit_up_score, 'reversal_score': reversal_score,
            }
        
        # Compute amount percentiles
        if all_amounts:
            amounts_sorted = sorted(all_amounts)
            n = len(amounts_sorted)
        else:
            amounts_sorted = []
            n = 0
        
        def amount_pct(amount):
            if n == 0:
                return 0.5
            # Find percentile
            count = sum(1 for a in amounts_sorted if a < amount)
            return count / n
        
        # Second pass: build FactorExposure objects
        for code, raw in raw_values.items():
            exposures[code] = FactorExposure(
                code=code,
                return_5d=raw['ret_5d'],
                return_20d=raw['ret_20d'],
                ma_bull_score=raw['ma_bull'],
                volume_ratio=raw['vol_ratio'],
                close_strength=raw['close_strength'],
                volatility=raw['volatility'],
                amount_percentile=amount_pct(raw['avg_amount']),
                limit_up_score=raw['limit_up_score'],
                reversal_score=raw['reversal_score'],
            )
        
        return exposures
    
    def compute_factor_weights(self, exposures: Dict[str, FactorExposure],
                                top_codes: List[str],
                                bottom_codes: List[str]) -> FactorWeights:
        """
        Compute factor weights based on Top200 vs Bottom200 difference
        
        For each factor, compute:
        IC = mean(Top200_factor) - mean(Bottom200_factor)
        Weight = max(0, IC) if IC > threshold
        """
        if not top_codes or not bottom_codes:
            return FactorWeights(date=date.today())
        
        top_exposures = [exposures[c] for c in top_codes if c in exposures]
        bottom_exposures = [exposures[c] for c in bottom_codes if c in exposures]
        
        if not top_exposures or not bottom_exposures:
            return FactorWeights(date=date.today())
        
        def factor_ic(top_vals, bottom_vals):
            """Compute information coefficient"""
            t_mean = np.mean(top_vals)
            b_mean = np.mean(bottom_vals)
            diff = t_mean - b_mean
            # Normalize by pooled std
            pooled_std = np.std(top_vals + bottom_vals)
            if pooled_std > 0:
                return diff / pooled_std
            return 0
        
        ics = {}
        weights = {}
        
        # 5-day momentum
        ics['return_5d'] = factor_ic(
            [e.return_5d for e in top_exposures],
            [e.return_5d for e in bottom_exposures])
        
        # 20-day momentum
        ics['return_20d'] = factor_ic(
            [e.return_20d for e in top_exposures],
            [e.return_20d for e in bottom_exposures])
        
        # MA bull
        ics['ma_bull'] = factor_ic(
            [e.ma_bull_score for e in top_exposures],
            [e.ma_bull_score for e in bottom_exposures])
        
        # Volume
        ics['volume'] = factor_ic(
            [e.volume_ratio for e in top_exposures],
            [e.volume_ratio for e in bottom_exposures])
        
        # Close strength
        ics['strength'] = factor_ic(
            [e.close_strength for e in top_exposures],
            [e.close_strength for e in bottom_exposures])
        
        # Low volatility (negative IC means top stocks have LOWER volatility)
        vol_ic = factor_ic(
            [e.volatility for e in top_exposures],
            [e.volatility for e in bottom_exposures])
        ics['low_vol'] = -vol_ic  # Flip sign: lower vol = better
        
        # Small cap (negative IC means top stocks have LOWER amount = smaller cap)
        cap_ic = factor_ic(
            [e.amount_percentile for e in top_exposures],
            [e.amount_percentile for e in bottom_exposures])
        ics['small_cap'] = -cap_ic  # Flip sign: smaller cap = better
        
        # Limit-up
        ics['limit_up'] = factor_ic(
            [e.limit_up_score for e in top_exposures],
            [e.limit_up_score for e in bottom_exposures])
        
        # Reversal
        ics['reversal'] = factor_ic(
            [e.reversal_score for e in top_exposures],
            [e.reversal_score for e in bottom_exposures])
        
        # Convert IC to weights (only positive ICs get weight)
        positive_ics = {k: max(0, v) for k, v in ics.items()}
        total_ic = sum(positive_ics.values())
        
        if total_ic > 0:
            for k, v in positive_ics.items():
                weights[k] = v / total_ic  # Normalize to sum to 1
        else:
            # All factors negative: use equal weights for momentum
            weights = {'return_5d': 0.4, 'return_20d': 0.2, 'volume': 0.2, 'strength': 0.2}
        
        return FactorWeights(date=date.today(), weights=weights, ic_values=ics)
    
    def select_stocks(self, all_day_bars: Dict[str, List[Bar]], 
                      trading_date: date,
                      top_n: int = 10) -> Tuple[List[Signal], FactorWeights]:
        """
        Main selection pipeline for a single day
        
        Returns:
            (signals, factor_weights)
        """
        # 1. Compute factor exposures
        exposures = self.compute_exposures(all_day_bars, trading_date)
        
        if not exposures:
            return [], FactorWeights(date=trading_date)
        
        # 2. Rank by 5-day return to get Top200/Bottom200
        ranked = sorted(exposures.items(), key=lambda x: x[1].return_5d, reverse=True)
        top200 = [code for code, _ in ranked[:self.top_n]]
        bottom200 = [code for code, _ in ranked[-self.top_n:]]
        
        # 3. Compute factor weights
        factor_weights = self.compute_factor_weights(exposures, top200, bottom200)
        
        # 4. Score all stocks with dynamic weights
        scored = []
        for code, exposure in exposures.items():
            score = factor_weights.score(exposure)
            scored.append((code, score, exposure))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        
        # 5. Build signals for top N
        signals = []
        for code, score, exposure in scored[:top_n]:
            signal = self._build_signal(code, all_day_bars, trading_date, score, exposure)
            if signal:
                signals.append(signal)
        
        return signals, factor_weights
    
    def _build_signal(self, code: str, all_day_bars: Dict[str, List[Bar]],
                      trading_date: date, score: float, 
                      exposure: FactorExposure) -> Optional[Signal]:
        """Build Signal object"""
        bars = all_day_bars.get(code)
        if not bars:
            return None
        
        idx = self._find_index(bars, trading_date)
        if idx < 0 or idx + 1 >= len(bars):
            return None
        
        next_day = bars[idx + 1].dt.date() if hasattr(bars[idx + 1].dt, 'date') else bars[idx + 1].dt
        
        # ATR
        trs = []
        for i in range(max(1, idx-19), idx+1):
            prev = bars[i-1].close
            tr = max(bars[i].high - bars[i].low,
                     abs(bars[i].high - prev),
                     abs(bars[i].low - prev))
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
            hold_time=48 * 5,
            confidence=min(1.0, max(0.1, score / 50)),
            atr_pct=atr_pct,
            mode=''
        )
    
    @staticmethod
    def _find_index(bars: List[Bar], trading_date: date) -> int:
        """Find bar index for trading_date"""
        for i, b in enumerate(bars):
            bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if bd == trading_date:
                return i
        return -1
