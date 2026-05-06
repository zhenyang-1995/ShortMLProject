"""
Market Regime Analyzer

Analyzes top 200 gainers and top 200 losers over 5-day windows
to identify the current market regime.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import date
from enum import Enum
import numpy as np

from data.tdx_parser import Bar


class MarketRegime(Enum):
    """Market regime types"""
    LIMIT_UP_RALLY = 'limit_up_rally'      # 连板行情
    TREND_RALLY = 'trend_rally'            # 趋势行情
    WEAK_MARKET = 'weak_market'            # 弱势行情
    CHOPPY_MARKET = 'choppy_market'        # 震荡行情
    UNKNOWN = 'unknown'


@dataclass
class RegimeFeatures:
    """Features extracted from top performers"""
    # Basic stats
    avg_return_5d: float = 0.0
    avg_return_20d: float = 0.0
    avg_volatility: float = 0.0
    avg_volume_ratio: float = 0.0
    avg_amount: float = 0.0
    
    # Trend features
    ma_bull_ratio: float = 0.0      # % with MA bullish alignment
    avg_close_to_high: float = 0.0  # Avg close/high ratio
    
    # Limit-up features
    limit_up_ratio: float = 0.0     # % with limit-up in last 5 days
    consecutive_limit_up_ratio: float = 0.0  # % with consecutive limit-ups
    
    # Distribution
    small_cap_ratio: float = 0.0    # % small cap (amount-based proxy)
    large_cap_ratio: float = 0.0    # % large cap
    
    # Prefix distribution
    prefix_600_ratio: float = 0.0
    prefix_688_ratio: float = 0.0
    prefix_605_ratio: float = 0.0


@dataclass
class DailyRegime:
    """Daily market regime analysis result"""
    date: date
    regime: MarketRegime
    confidence: float = 0.0
    top200_features: RegimeFeatures = field(default_factory=RegimeFeatures)
    bottom200_features: RegimeFeatures = field(default_factory=RegimeFeatures)
    market_breadth: Dict = field(default_factory=dict)


class MarketRegimeAnalyzer:
    """
    Analyze market regime by studying top/bottom performers.
    """
    
    def __init__(self, top_n: int = 200, lookback_days: int = 5):
        self.top_n = top_n
        self.lookback_days = lookback_days
    
    def analyze_day(self, all_day_bars: Dict[str, List[Bar]], 
                    trading_date: date) -> DailyRegime:
        """
        Analyze market regime for a single trading day
        
        Args:
            all_day_bars: {code: [Bar, ...]} for all stocks
            trading_date: Date to analyze
        
        Returns:
            DailyRegime
        """
        # Compute 5-day returns for all stocks
        stock_returns = []
        stock_features = {}
        
        for code, bars in all_day_bars.items():
            ret_5d, features = self._compute_5day_return(bars, trading_date, code)
            if ret_5d is not None:
                stock_returns.append((code, ret_5d))
                stock_features[code] = features
        
        if not stock_returns:
            return DailyRegime(date=trading_date, regime=MarketRegime.UNKNOWN)
        
        # Sort by return
        stock_returns.sort(key=lambda x: x[1], reverse=True)
        
        # Top 200 and bottom 200
        top200 = stock_returns[:self.top_n]
        bottom200 = stock_returns[-self.top_n:]
        
        # Extract features
        top_features = self._extract_group_features(top200, stock_features)
        bottom_features = self._extract_group_features(bottom200, stock_features)
        
        # Market breadth
        positive = sum(1 for _, r in stock_returns if r > 0)
        total = len(stock_returns)
        market_breadth = {
            'positive_ratio': positive / total,
            'avg_return': np.mean([r for _, r in stock_returns]),
            'median_return': np.median([r for _, r in stock_returns]),
            'total_stocks': total,
        }
        
        # Classify regime
        regime, confidence = self._classify_regime(
            top_features, bottom_features, market_breadth)
        
        return DailyRegime(
            date=trading_date,
            regime=regime,
            confidence=confidence,
            top200_features=top_features,
            bottom200_features=bottom_features,
            market_breadth=market_breadth
        )
    
    def _compute_5day_return(self, bars: List[Bar], trading_date: date, code: str = '') -> Tuple[Optional[float], Dict]:
        """
        Compute 5-day return and other features up to trading_date
        
        Returns:
            (return_5d, features_dict) or (None, {}) if insufficient data
        """
        # Find index of trading_date
        idx = -1
        for i, b in enumerate(bars):
            bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if bd == trading_date:
                idx = i
                break
        
        if idx < self.lookback_days or idx < 20:
            return None, {}
        
        # 5-day return
        current_close = bars[idx].close
        past_close = bars[idx - self.lookback_days].close
        return_5d = (current_close - past_close) / past_close if past_close > 0 else 0
        
        # 20-day return (momentum)
        past_20_close = bars[idx - 20].close
        return_20d = (current_close - past_20_close) / past_20_close if past_20_close > 0 else 0
        
        # Volatility (ATR/Close)
        atr_window = bars[idx-14:idx+1]
        trs = []
        for i in range(1, len(atr_window)):
            prev_close = atr_window[i-1].close
            tr = max(atr_window[i].high - atr_window[i].low,
                     abs(atr_window[i].high - prev_close),
                     abs(atr_window[i].low - prev_close))
            trs.append(tr)
        avg_tr = np.mean(trs) if trs else 0
        volatility = avg_tr / current_close if current_close > 0 else 0
        
        # Volume ratio vs 20-day average
        recent_vol = np.mean([b.vol for b in bars[idx-4:idx+1]])
        avg_vol_20 = np.mean([b.vol for b in bars[idx-19:idx+1]])
        volume_ratio = recent_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
        
        # Amount (as market cap proxy)
        avg_amount = np.mean([b.amount for b in bars[idx-4:idx+1]])
        
        # MA alignment (bullish = close > MA5 > MA10 > MA20)
        closes = np.array([b.close for b in bars[idx-19:idx+1]])
        ma5 = np.mean(closes[-5:])
        ma10 = np.mean(closes[-10:])
        ma20 = np.mean(closes)
        ma_bull = current_close > ma5 > ma10 > ma20
        
        # Close/High ratio (strength of close)
        close_to_high = current_close / bars[idx].high if bars[idx].high > 0 else 1.0
        
        # Limit-up detection (Chinese A-share: 10% limit for most, 20% for 688/300)
        limit_up_threshold = 0.20 if (code.startswith('688') or code.startswith('300')) else 0.10
        
        limit_up_count = 0
        consecutive_limit_up = 0
        max_consecutive = 0
        for i in range(idx - 4, idx + 1):
            if i > 0:
                day_return = (bars[i].close - bars[i-1].close) / bars[i-1].close
                if day_return >= limit_up_threshold * 0.99:  # Allow tiny tolerance
                    limit_up_count += 1
                    consecutive_limit_up += 1
                    max_consecutive = max(max_consecutive, consecutive_limit_up)
                else:
                    consecutive_limit_up = 0
        
        features = {
            'return_5d': return_5d,
            'return_20d': return_20d,
            'volatility': volatility,
            'volume_ratio': volume_ratio,
            'avg_amount': avg_amount,
            'ma_bull': ma_bull,
            'close_to_high': close_to_high,
            'limit_up_count': limit_up_count,
            'max_consecutive_limit_up': max_consecutive,
            'code': bars[idx],  # For prefix extraction
        }
        
        return return_5d, features
    
    def _extract_group_features(self, group: List[Tuple[str, float]], 
                                 all_features: Dict) -> RegimeFeatures:
        """Extract aggregate features from a group of stocks"""
        if not group:
            return RegimeFeatures()
        
        features_list = [all_features[code] for code, _ in group if code in all_features]
        if not features_list:
            return RegimeFeatures()
        
        total = len(features_list)
        
        rf = RegimeFeatures()
        rf.avg_return_5d = np.mean([f['return_5d'] for f in features_list])
        rf.avg_return_20d = np.mean([f['return_20d'] for f in features_list])
        rf.avg_volatility = np.mean([f['volatility'] for f in features_list])
        rf.avg_volume_ratio = np.mean([f['volume_ratio'] for f in features_list])
        rf.avg_amount = np.mean([f['avg_amount'] for f in features_list])
        rf.ma_bull_ratio = sum(1 for f in features_list if f['ma_bull']) / total
        rf.avg_close_to_high = np.mean([f['close_to_high'] for f in features_list])
        rf.limit_up_ratio = sum(1 for f in features_list if f['limit_up_count'] > 0) / total
        rf.consecutive_limit_up_ratio = sum(1 for f in features_list if f['max_consecutive_limit_up'] >= 2) / total
        
        # Amount-based cap proxy (using percentile)
        amounts = sorted([f['avg_amount'] for f in features_list])
        small_threshold = amounts[int(total * 0.3)] if total >= 3 else 0
        large_threshold = amounts[int(total * 0.7)] if total >= 3 else float('inf')
        rf.small_cap_ratio = sum(1 for f in features_list if f['avg_amount'] <= small_threshold) / total
        rf.large_cap_ratio = sum(1 for f in features_list if f['avg_amount'] >= large_threshold) / total
        
        # Prefix distribution
        codes = [code for code, _ in group]
        rf.prefix_600_ratio = sum(1 for c in codes if c.startswith('600')) / total
        rf.prefix_688_ratio = sum(1 for c in codes if c.startswith('688')) / total
        rf.prefix_605_ratio = sum(1 for c in codes if c.startswith('605')) / total
        
        return rf
    
    def _classify_regime(self, top_features: RegimeFeatures,
                          bottom_features: RegimeFeatures,
                          market_breadth: Dict) -> Tuple[MarketRegime, float]:
        """
        Classify market regime based on features
        
        Returns:
            (regime, confidence)
        """
        # Weak market: less than 30% stocks positive
        if market_breadth.get('positive_ratio', 0.5) < 0.30:
            confidence = 0.8 + (0.30 - market_breadth['positive_ratio'])
            return MarketRegime.WEAK_MARKET, min(1.0, confidence)
        
        # Limit-up rally: high limit-up ratio in top 200
        if top_features.limit_up_ratio > 0.15 and top_features.avg_return_5d > 0.20:
            confidence = min(1.0, top_features.limit_up_ratio * 3 + top_features.avg_return_5d)
            return MarketRegime.LIMIT_UP_RALLY, confidence
        
        # Trend rally: high MA bull ratio, low limit-up ratio
        if top_features.ma_bull_ratio > 0.40 and top_features.limit_up_ratio < 0.10:
            confidence = min(1.0, top_features.ma_bull_ratio * 1.5)
            return MarketRegime.TREND_RALLY, confidence
        
        # Default: choppy market
        confidence = 0.5
        return MarketRegime.CHOPPY_MARKET, confidence
