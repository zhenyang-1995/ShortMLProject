"""
Candidate Pool Builder - 候选龙头池构建

基于文档第7章：候选龙头池构建
识别5种模式：
1. 炸板回封 (Bomb & Reseal)
2. 放量突破 (Breakout)
3. 龙头反包 (Dragon Rebound)
4. 弱转强 (Weak to Strong)
5. 龙回头 (Dragon Comeback)
"""

from dataclasses import dataclass
from datetime import date
from typing import List, Dict, Optional
from statistics import mean

from features.microstructure import MicrostructureExtractor, extract_for_date


def _get_limit_up_pct(code: str) -> float:
    """根据股票代码返回涨停阈值（创业板/科创板20%，北交所30%，其余10%）"""
    if code.startswith('30') or code.startswith('68'):
        return 0.195
    if code.startswith('8') or code.startswith('9'):
        return 0.295
    return 0.095


@dataclass
class Candidate:
    """候选股"""
    code: str
    mode: str                       # 模式名称
    score: float                    # 模式匹配得分 (0-100)
    features: Dict                  # 提取的特征
    date: date                      # 触发日期


class CandidatePoolBuilder:
    """候选池构建器"""
    
    def __init__(self):
        self.modes = {
            'bomb_reseal': self._check_bomb_reseal,
            'breakout': self._check_breakout,
            'dragon_rebound': self._check_dragon_rebound,
            'weak_to_strong': self._check_weak_to_strong,
            'dragon_comeback': self._check_dragon_comeback,
            'trend_leader': self._check_trend_leader,
        }
    
    def build_pool(self, code: str, bars: List,
                   target_date: Optional[date] = None,
                   market_stats: Optional[Dict] = None,
                   min5_bars: Optional[List] = None) -> List[Candidate]:
        """
        为单只股票构建候选信号
        
        Args:
            code: 股票代码
            bars: 日线数据（按日期升序）
            target_date: 目标日期（用于避免未来函数，不传则默认bars[-1]）
            market_stats: 市场统计数据（用于判断情绪阶段）
            min5_bars: 5分钟数据（可选，用于提取Layer 3微结构特征）
        
        Returns:
            候选信号列表
        """
        if len(bars) < 60:
            return []
        
        # 如果指定了 target_date，截断数据到该日期（防止未来函数泄露）
        if target_date is not None:
            truncated = []
            for b in bars:
                d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if d <= target_date:
                    truncated.append(b)
                else:
                    break
            if len(truncated) < 60:
                return []
            bars = truncated
            # 同步截断 min5_bars
            if min5_bars:
                min5_truncated = []
                for b in min5_bars:
                    d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                    if d <= target_date:
                        min5_truncated.append(b)
                    else:
                        break
                min5_bars = min5_truncated if min5_truncated else None
        
        candidates = []
        today = bars[-1]
        
        # Extract microstructure features if 5-min data available
        micro_feat = None
        if min5_bars and len(bars) >= 2:
            yesterday = bars[-2]
            is_st = getattr(yesterday, 'is_st', False)
            micro_feat = extract_for_date(
                min5_bars, today.dt.date(), yesterday.close, is_st
            )
        
        for mode_name, check_fn in self.modes.items():
            result = check_fn(code, bars, micro_feat)
            if result:
                candidates.append(result)
        
        return candidates
    
    def _merge_micro(self, features: Dict, micro_feat) -> Dict:
        """Merge microstructure features into candidate features"""
        if micro_feat is None:
            return features
        features = dict(features)
        features['micro'] = {
            'morning_thrust': micro_feat.morning_thrust,
            'afternoon_thrust': micro_feat.afternoon_thrust,
            'last_30min_trend': micro_feat.last_30min_trend,
            'close_to_high': micro_feat.close_to_high,
            'intraday_range': micro_feat.intraday_range,
            'pressure_ratio': micro_feat.pressure_ratio,
            'vwap_position': micro_feat.vwap_position,
            'vwap_bounce_count': micro_feat.vwap_bounce_count,
            'morning_vol': micro_feat.morning_vol,
            'afternoon_vol': micro_feat.afternoon_vol,
            'limit_up_minute': micro_feat.limit_up_minute,
            'limit_style': micro_feat.limit_style,
            'open_count': micro_feat.open_count,
            'reseal_time': micro_feat.reseal_time,
        }
        return features

    # ------------------------------------------------------------------
    # 模式1: 炸板回封
    # ------------------------------------------------------------------
    def _check_bomb_reseal(self, code: str, bars: List,
                           micro_feat=None) -> Optional[Candidate]:
        """
        炸板回封模式识别
        
        条件：
        - 当日曾涨停但未封住（炸板）
        - 收盘重新封住涨停或接近涨停
        - 成交量是近20日平均的2倍以上
        """
        if len(bars) < 20:
            return None
        
        today = bars[-1]
        yesterday = bars[-2]
        
        # 计算涨跌幅
        change = (today.close - yesterday.close) / yesterday.close
        
        limit_up_pct = _get_limit_up_pct(code)
        # 必须涨停或接近涨停
        if change < limit_up_pct:
            return None
        
        # 判断是否炸板过：最高价触及涨停但收盘未封住，或盘中打开过
        # 简化：最高价=涨停价 且 (收盘<涨停价 或 上影线>0)
        limit_price = yesterday.close * (1 + limit_up_pct)
        touched_limit = today.high >= limit_price * 0.995
        resealed = today.close >= limit_price * 0.99
        
        if not touched_limit:
            return None
        
        # 成交量要求
        avg_vol_20 = mean(b.vol for b in bars[-20:])
        volume_ok = today.vol > avg_vol_20 * 2.0
        
        if not volume_ok:
            return None
        
        score = 70 if resealed else 50
        if today.close == today.high:  # 一字涨停或尾盘封死
            score += 20
        
        features = self._merge_micro({
            'change': change,
            'volume_ratio': today.vol / avg_vol_20,
            'resealed': resealed,
        }, micro_feat)

        # Adjust score with microstructure: better limit-up quality = higher score
        if micro_feat and micro_feat.limit_style is not None:
            if micro_feat.limit_style <= 1:  # 一字板 or 秒板
                score += 10
            elif micro_feat.limit_style == 2:  # 快速板
                score += 5
            if micro_feat.open_count == 0:  # 从未炸板
                score += 5
            elif micro_feat.open_count >= 2:  # 烂板
                score -= 10

        return Candidate(
            code=code,
            mode='bomb_reseal',
            score=min(100, score),
            features=features,
            date=today.dt.date()
        )
    
    # ------------------------------------------------------------------
    # 模式2: 放量突破
    # ------------------------------------------------------------------
    def _check_breakout(self, code: str, bars: List,
                        micro_feat=None) -> Optional[Candidate]:
        """
        放量突破模式识别
        
        条件：
        - 当日收盘价突破近60日最高价
        - 成交量是近20日平均的2倍以上
        - 涨幅 > 5%
        """
        if len(bars) < 60:
            return None
        
        today = bars[-1]
        yesterday = bars[-2]
        
        change = (today.close - yesterday.close) / yesterday.close
        if change < 0.05:
            return None
        
        # 突破近60日最高价
        high_60 = max(b.high for b in bars[-60:-1])  # 不含今日
        if today.close <= high_60:
            return None
        
        # 成交量要求
        avg_vol_20 = mean(b.vol for b in bars[-20:])
        volume_ratio = today.vol / avg_vol_20
        if volume_ratio < 2.0:
            return None
        
        score = 60 + min(30, (volume_ratio - 2.0) * 10)
        if change > 0.07:
            score += 10
        
        features = self._merge_micro({
            'change': change,
            'volume_ratio': volume_ratio,
            'breakout_pct': (today.close - high_60) / high_60,
        }, micro_feat)

        # Microstructure boost: strong morning thrust = better breakout
        if micro_feat and micro_feat.morning_thrust > 0.03:
            score += 5
        if micro_feat and micro_feat.pressure_ratio > 2.0:
            score += 3

        return Candidate(
            code=code,
            mode='breakout',
            score=min(100, score),
            features=features,
            date=today.dt.date()
        )
    
    # ------------------------------------------------------------------
    # 模式3: 龙头反包
    # ------------------------------------------------------------------
    def _check_dragon_rebound(self, code: str, bars: List,
                              micro_feat=None) -> Optional[Candidate]:
        """
        龙头反包模式识别
        
        条件：
        - 前1-3日有明显回调（跌幅>5%或长阴线）
        - 今日大涨反包（涨幅>5%且收盘高于前高）
        - 前期有连板或强势表现（近10日至少有1日涨停）
        """
        if len(bars) < 15:
            return None
        
        today = bars[-1]
        yesterday = bars[-2]
        
        change = (today.close - yesterday.close) / yesterday.close
        if change < 0.05:
            return None
        
        # 前1-3日有回调
        pullback = False
        pullback_low = today.close
        for i in range(2, 5):
            if len(bars) >= i + 1:
                prev = bars[-i]
                prev_prev = bars[-i-1]
                prev_change = (prev.close - prev_prev.close) / prev_prev.close
                if prev_change < -0.05:
                    pullback = True
                    pullback_low = min(pullback_low, prev.low)
        
        if not pullback:
            return None
        
        # 今日收盘反包前高
        recent_high = max(b.high for b in bars[-5:-1])
        if today.close < recent_high:
            return None
        
        # 前期有强势表现
        strong_before = False
        for b in bars[-15:-1]:
            idx = bars.index(b)
            if idx > 0:
                c = (b.close - bars[idx-1].close) / bars[idx-1].close
                if c > _get_limit_up_pct(code):
                    strong_before = True
                    break
        
        if not strong_before:
            return None
        
        score = 65
        if change > 0.07:
            score += 15
        
        features = self._merge_micro({
            'change': change,
            'pullback_low': pullback_low,
            'rebound_strength': (today.close - pullback_low) / pullback_low,
        }, micro_feat)

        # Microstructure: afternoon thrust confirms rebound continuation
        if micro_feat and micro_feat.afternoon_thrust > 0:
            score += 3

        return Candidate(
            code=code,
            mode='dragon_rebound',
            score=min(100, score),
            features=features,
            date=today.dt.date()
        )
    
    # ------------------------------------------------------------------
    # 模式4: 弱转强
    # ------------------------------------------------------------------
    def _check_weak_to_strong(self, code: str, bars: List,
                              micro_feat=None) -> Optional[Candidate]:
        """
        弱转强模式识别
        
        条件：
        - 前1-3日涨幅小或微跌（弱势）
        - 今日突然大涨（涨幅>5%）
        - 成交量是近20日平均的1.5倍以上
        - 开盘即强势（开盘涨幅>2%）
        """
        if len(bars) < 20:
            return None
        
        today = bars[-1]
        yesterday = bars[-2]
        
        change = (today.close - yesterday.close) / yesterday.close
        if change < 0.05:
            return None
        
        # 前1-3日弱势
        weak_before = True
        for i in range(2, 5):
            if len(bars) >= i + 1:
                prev = bars[-i]
                prev_prev = bars[-i-1]
                prev_change = (prev.close - prev_prev.close) / prev_prev.close
                if prev_change > 0.03:  # 前几天有一日涨>3%，不算弱
                    weak_before = False
                    break
        
        if not weak_before:
            return None
        
        # 成交量放大
        avg_vol_20 = mean(b.vol for b in bars[-20:])
        volume_ratio = today.vol / avg_vol_20
        if volume_ratio < 1.5:
            return None
        
        # 开盘强势
        open_gap = (today.open - yesterday.close) / yesterday.close
        if open_gap < 0.02:
            return None
        
        score = 60
        if open_gap > 0.05:
            score += 20
        if volume_ratio > 3.0:
            score += 15
        
        features = self._merge_micro({
            'change': change,
            'open_gap': open_gap,
            'volume_ratio': volume_ratio,
        }, micro_feat)

        # Microstructure: strong morning thrust validates weak-to-strong
        if micro_feat and micro_feat.morning_thrust > open_gap:
            score += 5  # Intraday momentum stronger than gap = real strength
        if micro_feat and micro_feat.vwap_bounce_count >= 2:
            score += 3  # Strong support at VWAP

        return Candidate(
            code=code,
            mode='weak_to_strong',
            score=min(100, score),
            features=features,
            date=today.dt.date()
        )
    
    # ------------------------------------------------------------------
    # 模式5: 龙回头
    # ------------------------------------------------------------------
    def _check_dragon_comeback(self, code: str, bars: List,
                               micro_feat=None) -> Optional[Candidate]:
        """
        龙回头模式识别
        
        条件：
        - 前期有连板或大涨（近20日最高涨幅>30%）
        - 回调到重要支撑位（MA20或前低附近）
        - 今日重新启动（涨幅>3%）
        - 成交量萎缩后重新放大
        """
        if len(bars) < 30:
            return None
        
        today = bars[-1]
        yesterday = bars[-2]
        
        change = (today.close - yesterday.close) / yesterday.close
        if change < 0.03:
            return None
        
        # 前期有大幅拉升
        high_20 = max(b.high for b in bars[-20:])
        low_after_high = None
        high_idx = None
        for i, b in enumerate(bars[-20:]):
            if b.high == high_20:
                high_idx = i
                break
        
        if high_idx is None or high_idx < 5:  # 高点必须至少在5天前
            return None
        
        # 计算从高点到今日的回调幅度
        pullback_pct = (today.close - high_20) / high_20
        if pullback_pct > -0.05:  # 回调不够深
            return None
        
        # 检查是否触及支撑（MA20）
        ma20 = mean(b.close for b in bars[-20:])
        near_support = today.low <= ma20 * 1.02  # 低点接近或触及MA20
        
        if not near_support:
            return None
        
        # 成交量萎缩后放大
        avg_vol_20 = mean(b.vol for b in bars[-20:])
        vol_trend_ok = today.vol > avg_vol_20 * 1.2
        
        if not vol_trend_ok:
            return None
        
        score = 60
        if change > 0.05:
            score += 15
        if pullback_pct < -0.15:  # 回调越深，反弹潜力越大
            score += 10
        
        features = self._merge_micro({
            'change': change,
            'pullback_pct': pullback_pct,
            'near_ma20': near_support,
            'volume_ratio': today.vol / avg_vol_20,
        }, micro_feat)

        # Microstructure: low volume pullback + volume surge today = confirmed
        if micro_feat and micro_feat.pressure_ratio > 1.5:
            score += 3

        return Candidate(
            code=code,
            mode='dragon_comeback',
            score=min(100, score),
            features=features,
            date=today.dt.date()
        )

    # ------------------------------------------------------------------
    # 模式6: 趋势龙头 (Trend Leader)
    # ------------------------------------------------------------------
    def _check_trend_leader(self, code: str, bars: List,
                            micro_feat=None) -> Optional[Candidate]:
        """
        趋势龙头模式识别

        条件：
        - 5日/10日/20日均线多头排列 (MA5 > MA10 > MA20)
        - 近5个交易日内出现过涨停板 (涨幅 >= 9.5%)
        - 连续5个交易日收盘价在5日均线之上
        - 当日涨幅 > 2%（保持强势，但不要求涨停）
        """
        if len(bars) < 25:
            return None

        today = bars[-1]
        yesterday = bars[-2]

        # 条件1: 5日/10日/20日均线多头排列
        ma5 = mean(b.close for b in bars[-5:])
        ma10 = mean(b.close for b in bars[-10:])
        ma20 = mean(b.close for b in bars[-20:])

        if not (ma5 > ma10 > ma20):
            return None

        # 条件2: 近5个交易日内出现过涨停板
        limit_up_pct = _get_limit_up_pct(code)
        # 近5日涨停检查（按实际涨停阈值）
        has_limit_up = False
        for i in range(-5, 0):
            if i - 1 >= -len(bars):
                prev_close = bars[i - 1].close
                day_change = (bars[i].close - prev_close) / prev_close
                if day_change >= limit_up_pct * 0.95:
                    has_limit_up = True
                    break

        if not has_limit_up:
            return None

        # 条件3: 连续5个交易日收盘价在5日均线之上
        above_ma5_streak = 0
        n = len(bars)
        for offset in range(-5, 0):
            idx = n + offset  # 转为正索引
            if idx - 4 >= 0:
                window5 = bars[idx - 4:idx + 1]
                ma5_i = mean(b.close for b in window5)
                if bars[idx].close > ma5_i:
                    above_ma5_streak += 1
                else:
                    break  # 连续性中断

        if above_ma5_streak < 5:
            return None

        # 条件4: 当日保持强势（涨幅 > 2%）
        change = (today.close - yesterday.close) / yesterday.close
        if change < 0.02:
            return None

        # 评分
        score = 60

        # 加分：均线发散程度
        ma_spread = (ma5 - ma20) / ma20
        if ma_spread > 0.10:
            score += 15  # 均线充分发散，趋势强劲
        elif ma_spread > 0.05:
            score += 8

        # 加分：涨停距今越近越好
        limit_up_recency = 5 - above_ma5_streak  # 如果 streak=5 说明一直在涨
        # 实际上我们已经在 streak 循环中确认了5日都在线上，这里直接用涨停距离
        # 重新计算涨停距今天数
        days_since_limit = None
        for i in range(-5, 0):
            if i - 1 >= -len(bars):
                prev_close = bars[i - 1].close
                day_change = (bars[i].close - prev_close) / prev_close
                if day_change >= limit_up_pct * 0.95:
                    days_since_limit = abs(i) - 1  # 0=今天，1=昨天...
                    break

        if days_since_limit is not None:
            if days_since_limit == 0:
                score += 10  # 今日涨停
            elif days_since_limit == 1:
                score += 7   # 昨日涨停
            else:
                score += 4   # 前几日涨停

        # 加分：当日量能健康（>1.2倍20日均量）
        avg_vol_20 = mean(b.vol for b in bars[-20:])
        volume_ratio = today.vol / avg_vol_20 if avg_vol_20 > 0 else 0
        if volume_ratio > 1.2:
            score += 5

        # 加分：收盘强度
        close_strength = today.close / today.high if today.high > 0 else 0
        if close_strength > 0.97:
            score += 5

        features = self._merge_micro({
            'change': change,
            'ma5': ma5,
            'ma10': ma10,
            'ma20': ma20,
            'ma_spread': ma_spread,
            'has_limit_up': has_limit_up,
            'days_since_limit': days_since_limit,
            'above_ma5_streak': above_ma5_streak,
            'volume_ratio': volume_ratio,
            'close_strength': close_strength,
        }, micro_feat)

        return Candidate(
            code=code,
            mode='trend_leader',
            score=min(100, score),
            features=features,
            date=today.dt.date()
        )
