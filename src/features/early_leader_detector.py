"""
Early Leader Detector - 龙头启动期识别（左侧信号）

解决当前系统"右侧追高"的结构性缺陷：
- 原系统：依赖涨停、MA多头排列、收盘强度99%等"已经大涨"的指标
- 本模块：在龙头刚启动、尚有分歧时识别，避免追高

彭道富思想落地："买在分歧，卖在一致"
"""

from dataclasses import dataclass
from datetime import date
from typing import List, Dict, Optional
from statistics import mean


@dataclass
class EarlyLeaderResult:
    code: str
    score: float          # 启动强度得分 0-100
    stage: str            # 'early'/'breakout'/'rebound'
    features: Dict          # 关键特征明细


class EarlyLeaderDetector:
    """
    识别处于启动初期的潜力龙头
    
    启动期特征（分歧阶段）：
    - 近3-5日首次出现显著上涨（但未连续涨停）
    - MA刚金叉或即将金叉（不是已经多头排列）
    - 成交量温和放大（1.5-3倍，不是爆量）
    - 收盘强度较高但非一字板（85-97%，有分歧）
    - 近10日无涨停历史（避免已经启动过的）
    """

    def detect(self, code: str, bars: List, target_date: Optional[date] = None) -> Optional[EarlyLeaderResult]:
        """
        检测单只股票是否处于启动期
        
        Args:
            code: 股票代码
            bars: 日线数据（已截断到target_date）
            target_date: 目标日期
            
        Returns:
            EarlyLeaderResult or None
        """
        if len(bars) < 30:
            return None
        
        if target_date is not None:
            truncated = []
            for b in bars:
                d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if d <= target_date:
                    truncated.append(b)
                else:
                    break
            bars = truncated
        
        if len(bars) < 20:
            return None
        
        today = bars[-1]
        yesterday = bars[-2]
        
        # 基本涨幅
        change = (today.close - yesterday.close) / yesterday.close if yesterday.close > 0 else 0
        
        # 启动期不要求当天必须大涨，但要求近3日有累计涨幅
        ret_3d = (today.close - bars[-4].close) / bars[-4].close if bars[-4].close > 0 else 0
        ret_5d = (today.close - bars[-6].close) / bars[-6].close if bars[-6].close > 0 else 0
        
        # 条件1: 近3日累计涨幅在 5%-20%（刚启动，不是已经翻倍）
        if not (0.05 <= ret_3d <= 0.25):
            return None
        
        # 条件2: 近10日内无涨停（避免已经启动过的）
        has_recent_limit_up = False
        for i in range(-10, 0):
            if i - 1 >= -len(bars):
                prev_c = bars[i - 1].close
                day_c = (bars[i].close - prev_c) / prev_c if prev_c > 0 else 0
                # 10%涨停线简化判断（不区分创业板，目的是排除已启动股）
                if day_c >= 0.095:
                    has_recent_limit_up = True
                    break
        if has_recent_limit_up:
            return None
        
        # 条件3: 成交量温和放大（量比 1.2-4.0）
        avg_vol_20 = mean(b.vol for b in bars[-20:])
        vol_ratio = today.vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
        if not (1.2 <= vol_ratio <= 4.0):
            return None
        
        # 条件4: 收盘强度有分歧（不是一字板，但强势收盘）
        close_strength = today.close / today.high if today.high > 0 else 0
        if not (0.82 <= close_strength <= 0.97):
            return None
        
        # 条件5: MA处于金叉初期或即将金叉（不是已经多头排列）
        ma5 = mean(b.close for b in bars[-5:])
        ma10 = mean(b.close for b in bars[-10:])
        ma20 = mean(b.close for b in bars[-20:])
        
        # 允许MA5>MA10但MA10不一定>MA20（金叉初期）
        ma_bull_early = (ma5 > ma10) or (today.close > ma5 > ma10 * 0.98)
        # 排除已经多头排列的（留给右侧信号）
        ma_already_bull = (today.close > ma5 > ma10 > ma20)
        
        if not ma_bull_early or ma_already_bull:
            return None
        
        # 条件6: 当日涨幅适中（2%-8%，不是涨停）
        if not (0.02 <= change <= 0.08):
            return None
        
        # 条件7: 无上影线过大（避免冲高回落）
        upper_shadow = (today.high - today.close) / today.close if today.close > 0 else 0
        if upper_shadow > 0.03:
            return None
        
        # 计算启动强度得分
        score = 0
        
        # 3日涨幅得分（越高越好，但上限20%）
        score += min(30, ret_3d * 150)
        
        # 量能得分
        if 1.5 <= vol_ratio <= 2.5:
            score += 25
        elif 1.2 <= vol_ratio <= 3.0:
            score += 15
        
        # 收盘强度得分
        score += close_strength * 20
        
        # MA金叉程度
        if ma5 > ma10 > ma20:
            score += 10
        elif ma5 > ma10:
            score += 20  # 刚金叉得分更高（早期）
        
        # 5日涨幅作为趋势确认
        if ret_5d >= 0.08:
            score += 10
        
        # 无 recent limit-up 加分（纯粹的启动期）
        score += 10
        
        score = min(100, score)
        
        return EarlyLeaderResult(
            code=code,
            score=round(score, 1),
            stage='early',
            features={
                'ret_3d': round(ret_3d, 4),
                'ret_5d': round(ret_5d, 4),
                'vol_ratio': round(vol_ratio, 2),
                'close_strength': round(close_strength, 3),
                'ma5': round(ma5, 2),
                'ma10': round(ma10, 2),
                'ma20': round(ma20, 2),
                'change': round(change, 4),
                'upper_shadow': round(upper_shadow, 4),
            }
        )

    def scan_market(self, all_day_bars: Dict[str, List], target_date: date) -> List[EarlyLeaderResult]:
        """扫描全市场，返回所有处于启动期的股票"""
        results = []
        for code, bars in all_day_bars.items():
            r = self.detect(code, bars, target_date)
            if r:
                results.append(r)
        
        # 按启动强度排序
        results.sort(key=lambda x: x.score, reverse=True)
        return results
