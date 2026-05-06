"""
Feature Engineering Pipeline: Layer 1-3 Integration

Combines:
- Layer 1: Daily momentum features
- Layer 2: Multi-period consistency (30/60 min)
- Layer 3: Intraday microstructure (5 min)

Output: Unified feature vector for ML model input.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import List, Dict, Optional, Tuple
from statistics import mean, stdev
import math

from data.tdx_parser import Bar, KLineResampler
from features.microstructure import MicrostructureExtractor


@dataclass
class FeatureVector:
    """Unified feature vector for a single stock on a single date"""
    code: str
    date: date

    # Layer 1: Daily momentum
    return_1d: float = 0.0
    return_5d: float = 0.0
    return_accel: float = 0.0
    return_zscore_20d: float = 0.0
    upper_shadow_pct: float = 0.0
    lower_shadow_pct: float = 0.0
    body_pct: float = 0.0
    range_pct: float = 0.0
    vol_ratio: float = 0.0
    amount_ratio: float = 0.0
    vol_price_divergence: float = 0.0
    price_position_boll: float = 0.0

    # Layer 2: Multi-period consistency
    trend_30m_bull: int = 0
    trend_60m_bull: int = 0
    alignment_score: int = 0

    # Layer 3: Microstructure
    morning_thrust: float = 0.0
    afternoon_thrust: float = 0.0
    last_30min_trend: float = 0.0
    close_to_high: float = 0.0
    intraday_range: float = 0.0
    pressure_ratio: float = 0.0
    vwap_position: float = 0.0
    vwap_bounce_count: int = 0
    morning_vol: float = 0.0
    afternoon_vol: float = 0.0
    limit_up_minute: Optional[float] = None
    limit_style: Optional[float] = None
    open_count: Optional[float] = None
    reseal_time: Optional[float] = None

    # Layer 4: Market regime (Step 2)
    market_trend_20d: float = 0.0
    market_volatility_20d: float = 0.0
    limit_up_ratio: float = 0.0
    ma_bull_ratio: float = 0.0

    # Raw dict for inspection
    raw: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """Convert to flat dict for DataFrame/ML input"""
        return {
            'code': self.code,
            'date': self.date,
            'return_1d': self.return_1d,
            'return_5d': self.return_5d,
            'return_accel': self.return_accel,
            'return_zscore_20d': self.return_zscore_20d,
            'upper_shadow_pct': self.upper_shadow_pct,
            'lower_shadow_pct': self.lower_shadow_pct,
            'body_pct': self.body_pct,
            'range_pct': self.range_pct,
            'vol_ratio': self.vol_ratio,
            'amount_ratio': self.amount_ratio,
            'vol_price_divergence': self.vol_price_divergence,
            'price_position_boll': self.price_position_boll,
            'trend_30m_bull': self.trend_30m_bull,
            'trend_60m_bull': self.trend_60m_bull,
            'alignment_score': self.alignment_score,
            'morning_thrust': self.morning_thrust,
            'afternoon_thrust': self.afternoon_thrust,
            'last_30min_trend': self.last_30min_trend,
            'close_to_high': self.close_to_high,
            'intraday_range': self.intraday_range,
            'pressure_ratio': self.pressure_ratio,
            'vwap_position': self.vwap_position,
            'vwap_bounce_count': self.vwap_bounce_count,
            'morning_vol': self.morning_vol,
            'afternoon_vol': self.afternoon_vol,
            'limit_up_minute': self.limit_up_minute if self.limit_up_minute is not None else -1,
            'limit_style': self.limit_style if self.limit_style is not None else -1,
            'open_count': self.open_count if self.open_count is not None else -1,
            'reseal_time': self.reseal_time if self.reseal_time is not None else -1,
            'market_trend_20d': self.market_trend_20d,
            'market_volatility_20d': self.market_volatility_20d,
            'limit_up_ratio': self.limit_up_ratio,
            'ma_bull_ratio': self.ma_bull_ratio,
        }


class FeatureEngine:
    """Layer 1-3 feature engineering pipeline"""

    def __init__(self):
        self.micro_extractor = MicrostructureExtractor()
        self.resampler = KLineResampler()

    def extract(self, code: str, day_bars: List[Bar],
                min5_bars: Optional[List[Bar]] = None,
                target_date: Optional[date] = None,
                market_stats: Optional[Dict] = None) -> Optional[FeatureVector]:
        """
        Extract complete Layer 1-3 feature vector for a single date.

        Args:
            code: Stock code
            day_bars: Daily bars (sorted ascending)
            min5_bars: 5-minute bars (optional, for Layer 2 & 3)
            target_date: Date to extract features for (default: last bar)

        Returns:
            FeatureVector or None if insufficient data
        """
        if len(day_bars) < 30:
            return None

        if target_date is None:
            target_date = day_bars[-1].dt.date() if hasattr(day_bars[-1].dt, 'date') else day_bars[-1].dt

        # Find target index
        target_idx = None
        for i, b in enumerate(day_bars):
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d == target_date:
                target_idx = i
                break

        if target_idx is None or target_idx < 20:
            return None

        today = day_bars[target_idx]
        yesterday = day_bars[target_idx - 1] if target_idx > 0 else today

        fv = FeatureVector(code=code, date=target_date)

        # ===================== Layer 1: Daily Momentum =====================
        self._extract_layer1(fv, day_bars, target_idx)

        # ===================== Layer 2: Multi-Period =====================
        if min5_bars and len(min5_bars) > 0:
            self._extract_layer2(fv, min5_bars, target_date)

        # ===================== Layer 3: Microstructure =====================
        if min5_bars and len(min5_bars) > 0:
            self._extract_layer3(fv, min5_bars, target_date, yesterday.close)

        # ===================== Layer 4: Market Regime =====================
        if market_stats:
            fv.market_trend_20d = market_stats.get('market_trend_20d', 0.0)
            fv.market_volatility_20d = market_stats.get('market_volatility_20d', 0.0)
            fv.limit_up_ratio = market_stats.get('limit_up_ratio', 0.0)
            fv.ma_bull_ratio = market_stats.get('ma_bull_ratio', 0.0)

        return fv

    # ------------------------------------------------------------------
    # Layer 1: Daily momentum features
    # ------------------------------------------------------------------
    def _extract_layer1(self, fv: FeatureVector, bars: List[Bar], idx: int):
        """Extract Layer 1 features from daily bars"""
        today = bars[idx]
        yesterday = bars[idx - 1] if idx > 0 else today

        # Returns
        fv.return_1d = (today.close - yesterday.close) / yesterday.close
        if idx >= 5:
            fv.return_5d = (today.close - bars[idx - 5].close) / bars[idx - 5].close
        if idx >= 2:
            r1 = (bars[idx - 1].close - bars[idx - 2].close) / bars[idx - 2].close
            r0 = fv.return_1d
            fv.return_accel = r0 - r1

        # Z-score of 20-day returns
        if idx >= 20:
            returns_20 = []
            for i in range(idx - 19, idx + 1):
                if i > 0:
                    ret = (bars[i].close - bars[i - 1].close) / bars[i - 1].close
                    returns_20.append(ret)
            if len(returns_20) > 1:
                m = mean(returns_20)
                s = stdev(returns_20) if len(returns_20) > 1 else 1e-6
                fv.return_zscore_20d = (fv.return_1d - m) / s if s > 0 else 0

        # K-line morphology
        prev_close = yesterday.close
        fv.upper_shadow_pct = (today.high - max(today.open, today.close)) / prev_close
        fv.lower_shadow_pct = (min(today.open, today.close) - today.low) / prev_close
        fv.body_pct = abs(today.close - today.open) / prev_close
        fv.range_pct = (today.high - today.low) / prev_close

        # Volume & amount ratios
        if idx >= 20:
            avg_vol_20 = mean(b.vol for b in bars[idx - 19:idx + 1])
            avg_amt_20 = mean(b.amount for b in bars[idx - 19:idx + 1])
            fv.vol_ratio = today.vol / avg_vol_20 if avg_vol_20 > 0 else 0
            fv.amount_ratio = today.amount / avg_amt_20 if avg_amt_20 > 0 else 0

        # Volume-price divergence
        fv.vol_price_divergence = fv.return_1d * fv.vol_ratio

        # Bollinger band position (20-day)
        if idx >= 20:
            closes_20 = [b.close for b in bars[idx - 19:idx + 1]]
            ma20 = mean(closes_20)
            std20 = stdev(closes_20) if len(closes_20) > 1 else 1e-6
            fv.price_position_boll = (today.close - ma20) / (0.5 * std20) if std20 > 0 else 0

    # ------------------------------------------------------------------
    # Layer 2: Multi-period consistency
    # ------------------------------------------------------------------
    def _extract_layer2(self, fv: FeatureVector, min5_bars: List[Bar], target_date: date):
        """Extract Layer 2 features from 5-min bars (resampled to 30/60 min)"""
        # Get 5-min bars for target date and prior days
        day_min5 = [b for b in min5_bars if b.dt.date() == target_date]
        if len(day_min5) < 48:
            return

        # Resample to 30-min and 60-min
        min30 = self.resampler.resample(day_min5, 30)
        min60 = self.resampler.resample(day_min5, 60)

        # 30-min trend: close > 10-period MA
        all_min30 = self._get_recent_bars(min5_bars, target_date, 30)
        if len(all_min30) >= 10:
            ma10_30m = mean(b.close for b in all_min30[-10:])
            fv.trend_30m_bull = 1 if all_min30[-1].close > ma10_30m else 0

        # 60-min trend: close > 10-period MA
        all_min60 = self._get_recent_bars(min5_bars, target_date, 60)
        if len(all_min60) >= 10:
            ma10_60m = mean(b.close for b in all_min60[-10:])
            fv.trend_60m_bull = 1 if all_min60[-1].close > ma10_60m else 0

        # Alignment score: sum of bullish signals
        fv.alignment_score = fv.trend_30m_bull + fv.trend_60m_bull

    def _get_recent_bars(self, min5_bars: List[Bar], target_date: date, target_minutes: int) -> List[Bar]:
        """Get recent resampled bars up to target_date"""
        # Get last N days of 5-min bars
        recent_5min = [b for b in min5_bars if b.dt.date() <= target_date]
        if len(recent_5min) < target_minutes // 5:
            return []
        resampled = self.resampler.resample(recent_5min, target_minutes)
        return resampled

    # ------------------------------------------------------------------
    # Layer 3: Microstructure
    # ------------------------------------------------------------------
    def _extract_layer3(self, fv: FeatureVector, min5_bars: List[Bar],
                        target_date: date, prev_close: float):
        """Extract Layer 3 features from 5-min bars"""
        day_min5 = [b for b in min5_bars if b.dt.date() == target_date]
        if len(day_min5) < 48:
            return

        micro = self.micro_extractor.extract(day_min5, prev_close, is_st=False)

        fv.morning_thrust = micro.morning_thrust
        fv.afternoon_thrust = micro.afternoon_thrust
        fv.last_30min_trend = micro.last_30min_trend
        fv.close_to_high = micro.close_to_high
        fv.intraday_range = micro.intraday_range
        fv.pressure_ratio = micro.pressure_ratio
        fv.vwap_position = micro.vwap_position
        fv.vwap_bounce_count = micro.vwap_bounce_count
        fv.morning_vol = micro.morning_vol
        fv.afternoon_vol = micro.afternoon_vol
        fv.limit_up_minute = micro.limit_up_minute
        fv.limit_style = micro.limit_style
        fv.open_count = micro.open_count
        fv.reseal_time = micro.reseal_time


# ----------------------------------------------------------------------
# Batch extraction utilities
# ----------------------------------------------------------------------
def extract_for_stock(code: str, day_bars: List[Bar],
                      min5_bars: Optional[List[Bar]] = None,
                      min_history: int = 30) -> List[FeatureVector]:
    """
    Extract feature vectors for all valid dates in history.

    Args:
        code: Stock code
        day_bars: Daily bars
        min5_bars: Optional 5-min bars
        min_history: Minimum history required

    Returns:
        List of FeatureVector (one per valid date)
    """
    engine = FeatureEngine()
    results = []

    for i in range(min_history, len(day_bars)):
        target_date = day_bars[i].dt.date() if hasattr(day_bars[i].dt, 'date') else day_bars[i].dt
        fv = engine.extract(code, day_bars, min5_bars, target_date)
        if fv:
            results.append(fv)

    return results


# ----------------------------------------------------------------------
# Market regime feature calculator (Step 2)
# ----------------------------------------------------------------------
def calc_market_features(all_day_bars: Dict[str, List[Bar]], target_date: date) -> Dict[str, float]:
    """
    计算市场环境特征（全市场截面指标）

    Args:
        all_day_bars: {code: [Bar]} 全市场日线数据
        target_date: 目标日期

    Returns:
        Dict with keys: market_trend_20d, market_volatility_20d, limit_up_ratio, ma_bull_ratio
    """
    ret_20d_list = []
    vol_20d_list = []
    limit_up_count = 0
    total_count = 0
    ma_bull_count = 0

    for code, bars in all_day_bars.items():
        idx = None
        for i, b in enumerate(bars):
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d == target_date:
                idx = i
                break

        if idx is None or idx < 20:
            continue

        total_count += 1

        # 20日收益率
        ret_20d = (bars[idx].close - bars[idx - 20].close) / bars[idx - 20].close
        ret_20d_list.append(ret_20d)

        # 20日波动率（日收益率标准差）
        daily_rets = []
        for i in range(idx - 19, idx + 1):
            if i > 0:
                r = (bars[i].close - bars[i - 1].close) / bars[i - 1].close
                daily_rets.append(r)
        if len(daily_rets) > 1:
            try:
                vol_20d_list.append(stdev(daily_rets))
            except:
                pass

        # 当日涨停
        change = (bars[idx].close - bars[idx - 1].close) / bars[idx - 1].close
        limit_thresh = 0.095 if not code.startswith(('30', '68')) else 0.195
        if change >= limit_thresh:
            limit_up_count += 1

        # MA5 > MA10
        if idx >= 10:
            closes_5 = [b.close for b in bars[idx - 4:idx + 1]]
            closes_10 = [b.close for b in bars[idx - 9:idx + 1]]
            ma5 = mean(closes_5)
            ma10 = mean(closes_10)
            if ma5 > ma10:
                ma_bull_count += 1

    result = {
        'market_trend_20d': mean(ret_20d_list) if ret_20d_list else 0.0,
        'market_volatility_20d': mean(vol_20d_list) if vol_20d_list else 0.0,
        'limit_up_ratio': limit_up_count / total_count if total_count > 0 else 0.0,
        'ma_bull_ratio': ma_bull_count / total_count if total_count > 0 else 0.0,
    }
    return result
