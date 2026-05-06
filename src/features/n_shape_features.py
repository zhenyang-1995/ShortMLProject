# -*- coding: utf-8 -*-
"""
N字反包形态专用特征工程

在T日收盘后，识别该股票是否处于N字反包结构的关键节点，
并提取N字结构特有的多周期特征。

形态定义（尾盘视角）：
1. 近期（T-12 ~ T-3日）出现过涨停板
2. 涨停次日未继续涨停（断板）
3. 随后出现2-6天的回调，回调低点不破涨停阳线低点（允许1.5%误差）
4. T日（当前日）出现反弹阳线，收盘价接近/突破涨停日高点，或形成明显反包
"""
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Dict, Optional, Tuple
from statistics import mean, stdev
import math
import numpy as np

from data.tdx_parser import Bar, KLineResampler
from features.microstructure import MicrostructureExtractor


@dataclass
class NShapeFeatures:
    """N字反包形态特征向量"""
    code: str
    date: date
    
    # === 涨停质量特征 ===
    limit_up_date: Optional[date] = None      # 涨停日
    limit_up_ret: float = 0.0                 # 涨停日涨幅
    limit_up_style: int = -1                  # 涨停风格(0一字 1秒板 2快速 3午后 4烂板)
    limit_up_minute: int = -1                 # 首次涨停分钟数
    limit_up_open_count: int = -1             # 开板次数
    limit_up_reseal: int = -1                 # 回封分钟数
    limit_up_vol_ratio: float = 0.0           # 涨停日量能/前20日平均量能
    
    # === 断板日特征（涨停次日）===
    break_day_ret: float = 0.0                # 断板日涨跌幅
    break_day_vol_ratio: float = 0.0          # 断板日量能/涨停日量能
    break_day_gap: float = 0.0                # 断板日开盘价相对涨停收盘的跳空幅度
    break_shadow_upper: float = 0.0           # 断板日上影线比例
    break_shadow_lower: float = 0.0           # 断板日下影线比例
    
    # === 回调段特征 ===
    pullback_days: int = 0                    # 回调天数
    pullback_depth: float = 0.0               # 回调最大深度(相对涨停收盘)
    pullback_avg_vol_ratio: float = 0.0       # 回调期间平均量能/涨停日量能
    pullback_last_vol_ratio: float = 0.0      # 回调最后一天量能/涨停日量能
    pullback_vol_shrink: float = 0.0          # 回调期间量能萎缩程度 (1 - 回调均量/涨停量)
    pullback_bounce_count: int = 0            # 回调期间出现的小反弹次数(日线级别)
    pullback_below_ma5: int = 0               # 收盘价跌破MA5的天数
    pullback_below_ma10: int = 0              # 收盘价跌破MA10的天数
    pullback_low_vs_limit_low: float = 0.0    # 回调低点/涨停低点
    
    # === 反包日(T日)特征 ===
    rebound_ret: float = 0.0                  # T日涨跌幅
    rebound_body_pct: float = 0.0             # T日阳线实体比例
    rebound_close_vs_limit_high: float = 0.0  # T日收盘/涨停高点
    rebound_vol_ratio: float = 0.0            # T日量能/回调均量
    rebound_vol_vs_limit: float = 0.0         # T日量能/涨停日量能
    rebound_upper_shadow: float = 0.0         # T日上影线比例
    rebound_lower_shadow: float = 0.0         # T日下影线比例
    rebound_gap_up: float = 0.0               # T日跳空高开幅度
    
    # === T日多周期微观特征 ===
    micro_morning_thrust: float = 0.0
    micro_afternoon_thrust: float = 0.0
    micro_last_30min_trend: float = 0.0
    micro_close_to_high: float = 0.0
    micro_pressure_ratio: float = 0.0
    micro_vwap_position: float = 0.0
    micro_vwap_bounce_count: int = 0
    micro_morning_vol: float = 0.0
    micro_afternoon_vol: float = 0.0
    
    # === 多周期趋势共振 (15min/30min/60min) ===
    trend_15m_bull: int = 0
    trend_30m_bull: int = 0
    trend_60m_bull: int = 0
    alignment_score: int = 0                  # 三个周期共振得分
    
    # === 均线与位置特征 ===
    price_vs_ma5: float = 0.0                 # 收盘/MA5
    price_vs_ma10: float = 0.0                # 收盘/MA10
    price_vs_ma20: float = 0.0                # 收盘/MA20
    ma5_above_ma10: int = 0                   # MA5>MA10
    ma10_above_ma20: int = 0                  # MA10>MA20
    boll_position: float = 0.0                # 布林带位置
    
    # === 市场环境和截面特征 ===
    market_trend_20d: float = 0.0
    market_volatility_20d: float = 0.0
    limit_up_ratio_market: float = 0.0        # 市场涨停比
    
    # === 原始信息 ===
    limit_close: float = 0.0
    limit_high: float = 0.0
    pullback_low: float = 0.0
    t_close: float = 0.0
    t_open: float = 0.0
    
    def to_vector(self) -> np.ndarray:
        """转换为模型输入向量"""
        vals = [
            self.limit_up_ret,
            self.limit_up_style,
            self.limit_up_minute,
            self.limit_up_open_count,
            self.limit_up_reseal,
            self.limit_up_vol_ratio,
            self.break_day_ret,
            self.break_day_vol_ratio,
            self.break_day_gap,
            self.break_shadow_upper,
            self.break_shadow_lower,
            self.pullback_days,
            self.pullback_depth,
            self.pullback_avg_vol_ratio,
            self.pullback_last_vol_ratio,
            self.pullback_vol_shrink,
            self.pullback_bounce_count,
            self.pullback_below_ma5,
            self.pullback_below_ma10,
            self.pullback_low_vs_limit_low,
            self.rebound_ret,
            self.rebound_body_pct,
            self.rebound_close_vs_limit_high,
            self.rebound_vol_ratio,
            self.rebound_vol_vs_limit,
            self.rebound_upper_shadow,
            self.rebound_lower_shadow,
            self.rebound_gap_up,
            self.micro_morning_thrust,
            self.micro_afternoon_thrust,
            self.micro_last_30min_trend,
            self.micro_close_to_high,
            self.micro_pressure_ratio,
            self.micro_vwap_position,
            self.micro_vwap_bounce_count,
            self.micro_morning_vol,
            self.micro_afternoon_vol,
            self.trend_15m_bull,
            self.trend_30m_bull,
            self.trend_60m_bull,
            self.alignment_score,
            self.price_vs_ma5,
            self.price_vs_ma10,
            self.price_vs_ma20,
            self.ma5_above_ma10,
            self.ma10_above_ma20,
            self.boll_position,
            self.market_trend_20d,
            self.market_volatility_20d,
            self.limit_up_ratio_market,
        ]
        return np.array(vals, dtype=np.float32)
    
    @staticmethod
    def feature_names() -> List[str]:
        return [
            'limit_up_ret', 'limit_up_style', 'limit_up_minute',
            'limit_up_open_count', 'limit_up_reseal', 'limit_up_vol_ratio',
            'break_day_ret', 'break_day_vol_ratio', 'break_day_gap',
            'break_shadow_upper', 'break_shadow_lower',
            'pullback_days', 'pullback_depth', 'pullback_avg_vol_ratio',
            'pullback_last_vol_ratio', 'pullback_vol_shrink',
            'pullback_bounce_count', 'pullback_below_ma5', 'pullback_below_ma10',
            'pullback_low_vs_limit_low',
            'rebound_ret', 'rebound_body_pct', 'rebound_close_vs_limit_high',
            'rebound_vol_ratio', 'rebound_vol_vs_limit',
            'rebound_upper_shadow', 'rebound_lower_shadow', 'rebound_gap_up',
            'micro_morning_thrust', 'micro_afternoon_thrust', 'micro_last_30min_trend',
            'micro_close_to_high', 'micro_pressure_ratio', 'micro_vwap_position',
            'micro_vwap_bounce_count', 'micro_morning_vol', 'micro_afternoon_vol',
            'trend_15m_bull', 'trend_30m_bull', 'trend_60m_bull', 'alignment_score',
            'price_vs_ma5', 'price_vs_ma10', 'price_vs_ma20',
            'ma5_above_ma10', 'ma10_above_ma20', 'boll_position',
            'market_trend_20d', 'market_volatility_20d', 'limit_up_ratio_market',
        ]


class NShapeFeatureExtractor:
    """N字反包形态特征提取器"""
    
    def __init__(self):
        self.micro_extractor = MicrostructureExtractor()
        self.resampler = KLineResampler()
    
    def extract(self, code: str, day_bars: List[Bar],
                min5_bars: Optional[List[Bar]] = None,
                target_date: Optional[date] = None,
                market_stats: Optional[Dict] = None) -> Optional[NShapeFeatures]:
        """
        在target_date日收盘后，判断该股票是否处于N字反包节点，如果是则提取特征。
        
        Returns:
            NShapeFeatures if N-shape detected, else None
        """
        if len(day_bars) < 40:
            return None
        
        if target_date is None:
            target_date = day_bars[-1].dt.date() if hasattr(day_bars[-1].dt, 'date') else day_bars[-1].dt
        
        # 找到target_date的索引
        t_idx = None
        for i, b in enumerate(day_bars):
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d == target_date:
                t_idx = i
                break
        
        if t_idx is None or t_idx < 20:
            return None
        
        recent = day_bars[max(0, t_idx - 19):t_idx + 1]  # 最近20根到T日
        
        # 搜索N字结构：找涨停日 -> 断板 -> 回调 -> T日反包
        n_shape = self._detect_n_shape(recent, t_idx, day_bars)
        if n_shape is None:
            return None
        
        limit_idx_rel, limit_idx_abs = n_shape['limit_idx']
        break_idx_rel, break_idx_abs = n_shape['break_idx']
        pullback_end_rel, pullback_end_abs = n_shape['pullback_end_idx']
        
        nf = NShapeFeatures(code=code, date=target_date)
        
        # === 涨停信息 ===
        limit_bar = day_bars[limit_idx_abs]
        limit_prev = day_bars[limit_idx_abs - 1]
        nf.limit_up_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
        nf.limit_up_ret = (limit_bar.close - limit_prev.close) / limit_prev.close
        nf.limit_close = limit_bar.close
        nf.limit_high = limit_bar.high
        
        # 涨停日量能比
        if limit_idx_abs >= 20:
            avg_vol_20 = mean(b.vol for b in day_bars[limit_idx_abs - 19:limit_idx_abs + 1])
            nf.limit_up_vol_ratio = limit_bar.vol / avg_vol_20 if avg_vol_20 > 0 else 0
        
        # 涨停质量（需要5分钟数据）
        if min5_bars:
            day_min5_limit = [b for b in min5_bars if b.dt.date() == nf.limit_up_date]
            if len(day_min5_limit) >= 48:
                micro_limit = self.micro_extractor.extract(day_min5_limit, limit_prev.close, is_st=False)
                nf.limit_up_style = micro_limit.limit_style if micro_limit.limit_style is not None else -1
                nf.limit_up_minute = micro_limit.limit_up_minute if micro_limit.limit_up_minute is not None else -1
                nf.limit_up_open_count = micro_limit.open_count if micro_limit.open_count is not None else -1
                nf.limit_up_reseal = micro_limit.reseal_time if micro_limit.reseal_time is not None else -1
        
        # === 断板日信息 ===
        break_bar = day_bars[break_idx_abs]
        nf.break_day_ret = (break_bar.close - limit_bar.close) / limit_bar.close
        nf.break_day_vol_ratio = break_bar.vol / limit_bar.vol if limit_bar.vol > 0 else 0
        nf.break_day_gap = (break_bar.open - limit_bar.close) / limit_bar.close
        nf.break_shadow_upper = (break_bar.high - max(break_bar.open, break_bar.close)) / limit_bar.close
        nf.break_shadow_lower = (min(break_bar.open, break_bar.close) - break_bar.low) / limit_bar.close
        
        # === 回调段信息 ===
        pullback_bars = day_bars[break_idx_abs:pullback_end_abs + 1]
        nf.pullback_days = len(pullback_bars)
        nf.pullback_low = min(b.low for b in pullback_bars)
        nf.pullback_depth = (nf.pullback_low - limit_bar.close) / limit_bar.close
        nf.pullback_low_vs_limit_low = nf.pullback_low / limit_bar.low if limit_bar.low > 0 else 0
        
        pullback_vols = [b.vol for b in pullback_bars]
        nf.pullback_avg_vol_ratio = mean(pullback_vols) / limit_bar.vol if limit_bar.vol > 0 else 0
        nf.pullback_last_vol_ratio = pullback_vols[-1] / limit_bar.vol if limit_bar.vol > 0 else 0
        nf.pullback_vol_shrink = 1 - nf.pullback_avg_vol_ratio
        
        # 回调期间小反弹次数（某天的低点高于前一天的低点且收阳线）
        bounce_cnt = 0
        for i in range(1, len(pullback_bars)):
            if pullback_bars[i].close > pullback_bars[i].open and pullback_bars[i].low > pullback_bars[i-1].low:
                bounce_cnt += 1
        nf.pullback_bounce_count = bounce_cnt
        
        # 回调期间跌破MA5/MA10天数
        below_ma5 = 0
        below_ma10 = 0
        for i in range(break_idx_abs, pullback_end_abs + 1):
            if i >= 5:
                ma5 = mean(b.close for b in day_bars[i-4:i+1])
                if day_bars[i].close < ma5:
                    below_ma5 += 1
            if i >= 10:
                ma10 = mean(b.close for b in day_bars[i-9:i+1])
                if day_bars[i].close < ma10:
                    below_ma10 += 1
        nf.pullback_below_ma5 = below_ma5
        nf.pullback_below_ma10 = below_ma10
        
        # === T日（反包日）信息 ===
        t_bar = day_bars[t_idx]
        nf.t_close = t_bar.close
        nf.t_open = t_bar.open
        nf.rebound_ret = (t_bar.close - day_bars[t_idx - 1].close) / day_bars[t_idx - 1].close
        nf.rebound_body_pct = abs(t_bar.close - t_bar.open) / day_bars[t_idx - 1].close
        nf.rebound_close_vs_limit_high = t_bar.close / limit_bar.high if limit_bar.high > 0 else 0
        nf.rebound_vol_ratio = t_bar.vol / (mean(pullback_vols) + 1e-6)
        nf.rebound_vol_vs_limit = t_bar.vol / limit_bar.vol if limit_bar.vol > 0 else 0
        nf.rebound_upper_shadow = (t_bar.high - max(t_bar.open, t_bar.close)) / day_bars[t_idx - 1].close
        nf.rebound_lower_shadow = (min(t_bar.open, t_bar.close) - t_bar.low) / day_bars[t_idx - 1].close
        nf.rebound_gap_up = (t_bar.open - day_bars[t_idx - 1].close) / day_bars[t_idx - 1].close
        
        # === T日微观特征 ===
        if min5_bars:
            day_min5_t = [b for b in min5_bars if b.dt.date() == target_date]
            if len(day_min5_t) >= 48:
                micro_t = self.micro_extractor.extract(day_min5_t, day_bars[t_idx - 1].close, is_st=False)
                nf.micro_morning_thrust = micro_t.morning_thrust
                nf.micro_afternoon_thrust = micro_t.afternoon_thrust
                nf.micro_last_30min_trend = micro_t.last_30min_trend
                nf.micro_close_to_high = micro_t.close_to_high
                nf.micro_pressure_ratio = micro_t.pressure_ratio
                nf.micro_vwap_position = micro_t.vwap_position
                nf.micro_vwap_bounce_count = micro_t.vwap_bounce_count
                nf.micro_morning_vol = micro_t.morning_vol
                nf.micro_afternoon_vol = micro_t.afternoon_vol
        
        # === 多周期趋势（15/30/60分钟）===
        if min5_bars:
            self._extract_multi_timeframe(nf, min5_bars, target_date)
        
        # === 均线与位置特征 ===
        if t_idx >= 20:
            closes_5 = [b.close for b in day_bars[t_idx-4:t_idx+1]]
            closes_10 = [b.close for b in day_bars[t_idx-9:t_idx+1]]
            closes_20 = [b.close for b in day_bars[t_idx-19:t_idx+1]]
            ma5 = mean(closes_5)
            ma10 = mean(closes_10)
            ma20 = mean(closes_20)
            nf.price_vs_ma5 = t_bar.close / ma5 if ma5 > 0 else 0
            nf.price_vs_ma10 = t_bar.close / ma10 if ma10 > 0 else 0
            nf.price_vs_ma20 = t_bar.close / ma20 if ma20 > 0 else 0
            nf.ma5_above_ma10 = 1 if ma5 > ma10 else 0
            nf.ma10_above_ma20 = 1 if ma10 > ma20 else 0
            std20 = stdev(closes_20) if len(closes_20) > 1 else 1e-6
            nf.boll_position = (t_bar.close - ma20) / (0.5 * std20) if std20 > 0 else 0
        
        # === 市场环境 ===
        if market_stats:
            nf.market_trend_20d = market_stats.get('market_trend_20d', 0.0)
            nf.market_volatility_20d = market_stats.get('market_volatility_20d', 0.0)
            nf.limit_up_ratio_market = market_stats.get('limit_up_ratio', 0.0)
        
        return nf
    
    def _detect_n_shape(self, recent: List[Bar], t_idx_abs: int, all_day_bars: List[Bar]) -> Optional[Dict]:
        """
        在recent（最近20根日线，以T日结尾）中检测N字结构。
        返回N字结构的关键索引，或None。
        
        要求：
        - 涨停日在T日之前至少3天、最多12天
        - 涨停次日未继续涨停
        - 回调2-6天，不破涨停低点*0.985
        - T日是阳线，且收盘价>=涨停高点*0.98（完全或接近反包）
        """
        t_rel = len(recent) - 1  # T日在recent中的相对位置
        t_bar = recent[t_rel]
        
        # T日必须是阳线
        if t_bar.close <= t_bar.open:
            return None
        
        # 搜索涨停日：从t_rel-3往前到max(1, t_rel-12)
        for li_rel in range(t_rel - 3, max(0, t_rel - 13), -1):
            if li_rel < 1:
                continue
            limit_bar = recent[li_rel]
            limit_prev = recent[li_rel - 1]
            
            # 判断是否涨停
            ret = (limit_bar.close - limit_prev.close) / limit_prev.close
            if ret < 0.095:
                continue
            
            limit_idx_abs = t_idx_abs - (t_rel - li_rel)
            if limit_idx_abs < 1:
                continue
            
            # 涨停次日必须存在
            if li_rel + 1 > t_rel:
                continue
            break_rel = li_rel + 1
            break_bar = recent[break_rel]
            
            # 次日不能继续涨停
            next_ret = (break_bar.close - limit_bar.close) / limit_bar.close
            if next_ret >= 0.095:
                continue
            
            break_idx_abs = t_idx_abs - (t_rel - break_rel)
            
            # 回调段：break到T日前一天
            pullback_end_rel = t_rel - 1
            pullback_end_abs = t_idx_abs - 1
            
            if pullback_end_rel < break_rel:
                continue
            
            pullback_bars = recent[break_rel:pullback_end_rel + 1]
            if len(pullback_bars) < 2 or len(pullback_bars) > 7:
                continue
            
            # 回调深度
            min_close = min(b.close for b in pullback_bars)
            min_low = min(b.low for b in pullback_bars)
            pullback_depth = (min_close - limit_bar.close) / limit_bar.close
            
            # 回调不能破涨停低点太多
            if min_low < limit_bar.low * 0.985:
                continue
            if pullback_depth < -0.18:
                continue
            if pullback_depth > -0.005:
                continue
            
            # T日收盘价必须接近或突破涨停高点
            if t_bar.close < limit_bar.high * 0.98:
                continue
            
            return {
                'limit_idx': (li_rel, limit_idx_abs),
                'break_idx': (break_rel, break_idx_abs),
                'pullback_end_idx': (pullback_end_rel, pullback_end_abs),
            }
        
        return None
    
    def _extract_multi_timeframe(self, nf: NShapeFeatures, min5_bars: List[Bar], target_date: date):
        """提取15/30/60分钟趋势特征"""
        # 获取最近足够长的5分钟数据（至少5天）
        recent_5min = [b for b in min5_bars if b.dt.date() <= target_date]
        if len(recent_5min) < 240:  # 5天 * 48根
            return
        
        # 合成15/30/60分钟线
        min15 = self.resampler.resample(recent_5min, 15)
        min30 = self.resampler.resample(recent_5min, 30)
        min60 = self.resampler.resample(recent_5min, 60)
        
        # 计算趋势：close > 10周期EMA
        def _trend_bull(bars: List[Bar]) -> int:
            if len(bars) < 10:
                return 0
            closes = [b.close for b in bars]
            ema10 = self._ema(closes, 10)
            return 1 if closes[-1] > ema10[-1] else 0
        
        nf.trend_15m_bull = _trend_bull(min15)
        nf.trend_30m_bull = _trend_bull(min30)
        nf.trend_60m_bull = _trend_bull(min60)
        nf.alignment_score = nf.trend_15m_bull + nf.trend_30m_bull + nf.trend_60m_bull
    
    @staticmethod
    def _ema(values: List[float], period: int) -> List[float]:
        alpha = 2.0 / (period + 1)
        ema = [values[0]]
        for i in range(1, len(values)):
            ema.append(alpha * values[i] + (1 - alpha) * ema[-1])
        return ema
