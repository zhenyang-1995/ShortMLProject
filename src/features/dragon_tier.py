"""
龙头等级分类器 (Dragon Tier Classifier)

基于彭道富龙头思想，将强势股分为四级：
- T1 总龙：全市场最强，引领全局
- T2 真龙：市场公认龙头，具有板块带动性（代理指标）
- T3 准龙：板块内最强，但未获得全市场聚焦
- T4 疑似龙：有龙头雏形，但缺少市场确认

不依赖板块映射数据，使用全市场截面排名作为代理指标。
"""

from dataclasses import dataclass
from datetime import date
from typing import List, Dict, Optional
from statistics import mean


def _get_limit_up_pct(code: str) -> float:
    """根据股票代码返回涨停阈值（创业板/科创板20%，北交所30%，其余10%）"""
    if code.startswith('30') or code.startswith('68'):
        return 0.195
    if code.startswith('8') or code.startswith('9'):
        return 0.295
    return 0.095


@dataclass
class TierResult:
    """龙头等级判定结果"""
    code: str
    tier: str                       # 'T1'/'T2'/'T3'/'T4'
    tier_name: str                  # '总龙'/'真龙'/'准龙'/'疑似龙'
    score: float                    # 等级得分 (0-100)
    details: Dict                   # 判定依据明细


class DragonTierClassifier:
    """
    龙头四级定级系统
    
    核心逻辑：基于当日全市场截面排名 + 近期强势特征综合判定
    """

    def __init__(self):
        pass

    def classify_all(self, all_day_bars: Dict[str, List],
                     target_date: date,
                     min_history: int = 20) -> Dict[str, TierResult]:
        """
        对全市场股票进行龙头等级分类
        
        Args:
            all_day_bars: {code: [Bar, ...]} 日线数据
            target_date: 目标日期
            min_history: 最小历史天数
            
        Returns:
            {code: TierResult}
        """
        # Step 1: 收集所有股票在目标日期的指标
        metrics = []
        for code, bars in all_day_bars.items():
            if len(bars) < min_history:
                continue
            m = self._calc_metrics(code, bars, target_date)
            if m:
                metrics.append(m)

        if not metrics:
            return {}

        # Step 2: 计算全市场截面排名
        ranked = self._rank_cross_section(metrics)

        # Step 3: 逐只定级
        results = {}
        for m in ranked:
            tier, tier_name, score, details = self._assign_tier(m, ranked)
            results[m['code']] = TierResult(
                code=m['code'],
                tier=tier,
                tier_name=tier_name,
                score=score,
                details=details
            )

        return results

    def classify_single(self, code: str, bars: List,
                        all_metrics: List[Dict],
                        target_date: date) -> Optional[TierResult]:
        """对单只股票定级（需要预计算的全市场指标列表）"""
        if not all_metrics:
            return None

        # 找到该股票的指标
        my_metric = None
        for m in all_metrics:
            if m['code'] == code:
                my_metric = m
                break
        if not my_metric:
            return None

        tier, tier_name, score, details = self._assign_tier(my_metric, all_metrics)
        return TierResult(
            code=code, tier=tier, tier_name=tier_name,
            score=score, details=details
        )

    def _calc_metrics(self, code: str, bars: List, target_date: date) -> Optional[Dict]:
        """计算单只股票的关键指标"""
        # 找到 target_date 对应的索引
        idx = None
        for i, b in enumerate(bars):
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d == target_date:
                idx = i
                break
        if idx is None or idx < 5:
            return None

        today = bars[idx]
        yesterday = bars[idx - 1]

        # 基本指标
        change = (today.close - yesterday.close) / yesterday.close if yesterday.close > 0 else 0
        amount = today.amount

        # 收盘强度
        close_strength = today.close / today.high if today.high > 0 else 0

        # 近5日累计涨幅
        start_5d = bars[max(0, idx - 4)]
        ret_5d = (today.close - start_5d.close) / start_5d.close if start_5d.close > 0 else 0

        # 近20日累计涨幅
        start_20d = bars[max(0, idx - 19)]
        ret_20d = (today.close - start_20d.close) / start_20d.close if start_20d.close > 0 else 0

        # 是否在5日线上
        ma5 = mean(b.close for b in bars[max(0, idx - 4):idx + 1])
        above_ma5 = today.close > ma5

        # 连续在5日线上天数
        consecutive_above_ma5 = 0
        for j in range(idx, max(-1, idx - 20), -1):
            window = bars[max(0, j - 4):j + 1]
            ma5_j = mean(b.close for b in window)
            if bars[j].close > ma5_j:
                consecutive_above_ma5 += 1
            else:
                break

        # 近3日是否有涨停
        limit_up_recent = False
        limit_up_count_5d = 0
        for j in range(max(0, idx - 4), idx + 1):
            if j > 0:
                prev_c = bars[j - 1].close
                day_c = (bars[j].close - prev_c) / prev_c if prev_c > 0 else 0
                if day_c >= _get_limit_up_pct(code):
                    limit_up_count_5d += 1
                    if j >= idx - 2:
                        limit_up_recent = True

        # 涨停时间代理（用开盘 gap 代理，gap 越大越可能早盘涨停）
        open_gap = (today.open - yesterday.close) / yesterday.close if yesterday.close > 0 else 0

        # 量比
        avg_vol_20 = mean(b.vol for b in bars[max(0, idx - 19):idx + 1])
        volume_ratio = today.vol / avg_vol_20 if avg_vol_20 > 0 else 1.0

        # 均线多头排列
        ma10 = mean(b.close for b in bars[max(0, idx - 9):idx + 1])
        ma20 = mean(b.close for b in bars[max(0, idx - 19):idx + 1])
        ma_bull = (today.close > ma5 > ma10 > ma20)

        return {
            'code': code,
            'change': change,
            'amount': amount,
            'close_strength': close_strength,
            'ret_5d': ret_5d,
            'ret_20d': ret_20d,
            'above_ma5': above_ma5,
            'consecutive_above_ma5': consecutive_above_ma5,
            'limit_up_recent': limit_up_recent,
            'limit_up_count_5d': limit_up_count_5d,
            'open_gap': open_gap,
            'volume_ratio': volume_ratio,
            'ma_bull': ma_bull,
        }

    def _rank_cross_section(self, metrics: List[Dict]) -> List[Dict]:
        """计算全市场截面排名分位数"""
        n = len(metrics)
        if n == 0:
            return metrics

        def rank_pct(values, reverse=True):
            """计算排名分位数（1.0=第一名，0.0=最后一名）"""
            sorted_vals = sorted(values, reverse=reverse)
            return {v: 1.0 - (i / max(1, len(sorted_vals) - 1)) for i, v in enumerate(sorted_vals)}

        # 各指标排名
        change_rank = rank_pct([m['change'] for m in metrics])
        amount_rank = rank_pct([m['amount'] for m in metrics])
        ret5_rank = rank_pct([m['ret_5d'] for m in metrics])
        ret20_rank = rank_pct([m['ret_20d'] for m in metrics])
        strength_rank = rank_pct([m['close_strength'] for m in metrics])
        vol_ratio_rank = rank_pct([m['volume_ratio'] for m in metrics])
        open_gap_rank = rank_pct([m['open_gap'] for m in metrics])

        for m in metrics:
            m['change_rank_pct'] = change_rank[m['change']]
            m['amount_rank_pct'] = amount_rank[m['amount']]
            m['ret5_rank_pct'] = ret5_rank[m['ret_5d']]
            m['ret20_rank_pct'] = ret20_rank[m['ret_20d']]
            m['strength_rank_pct'] = strength_rank[m['close_strength']]
            m['vol_ratio_rank_pct'] = vol_ratio_rank[m['volume_ratio']]
            m['open_gap_rank_pct'] = open_gap_rank[m['open_gap']]

        return metrics

    def _assign_tier(self, m: Dict, all_metrics: List[Dict]) -> tuple:
        """根据指标判定龙头等级"""
        n = len(all_metrics)

        # --- T1 总龙判定 ---
        t1_conditions = 0
        t1_details = []

        # 当日涨幅全市场Top5% 或 涨停
        limit_up_pct = _get_limit_up_pct(m['code'])
        if m['change'] >= limit_up_pct or m['change_rank_pct'] >= 0.95:
            t1_conditions += 1
            t1_details.append('涨幅Top5%')

        # 近5日涨幅全市场Top10%
        if m['ret5_rank_pct'] >= 0.90:
            t1_conditions += 1
            t1_details.append('5日涨幅Top10%')

        # 成交额全市场Top20%（确保流动性）
        if m['amount_rank_pct'] >= 0.80:
            t1_conditions += 1
            t1_details.append('成交额Top20%')

        # 收盘强度极高 + 均线多头
        if m['close_strength'] >= 0.99 and m['ma_bull']:
            t1_conditions += 1
            t1_details.append('收盘强度99%+均线多头')

        # 近5日有2次以上涨停
        if m['limit_up_count_5d'] >= 2:
            t1_conditions += 1
            t1_details.append('5日2次+涨停')

        if t1_conditions >= 3:
            score = 70 + min(30, t1_conditions * 5 + m['change_rank_pct'] * 10)
            details = {
                'conditions': t1_details,
                'count': t1_conditions,
                'change': m['change'],
                'ret_5d': m['ret_5d'],
                'close_strength': m['close_strength'],
                'volume_ratio': m['volume_ratio'],
                'consecutive_above_ma5': m['consecutive_above_ma5'],
                'limit_up_recent': m['limit_up_recent'],
                'limit_up_count_5d': m['limit_up_count_5d'],
            }
            return 'T1', '总龙', score, details

        # --- T2 真龙判定 ---
        t2_conditions = 0
        t2_details = []

        if m['change'] >= 0.07 or m['change_rank_pct'] >= 0.85:
            t2_conditions += 1
            t2_details.append('涨幅Top15%')

        if m['close_strength'] >= 0.97:
            t2_conditions += 1
            t2_details.append('收盘强度97%+')

        if m['limit_up_recent']:
            t2_conditions += 1
            t2_details.append('近3日有涨停')

        if m['volume_ratio'] >= 1.5:
            t2_conditions += 1
            t2_details.append('量比>1.5')

        if m['consecutive_above_ma5'] >= 3:
            t2_conditions += 1
            t2_details.append('连续3日>MA5')

        if m['ret5_rank_pct'] >= 0.70:
            t2_conditions += 1
            t2_details.append('5日涨幅Top30%')

        if t2_conditions >= 4:
            score = 55 + min(25, t2_conditions * 4 + m['change_rank_pct'] * 5)
            details = {
                'conditions': t2_details,
                'count': t2_conditions,
                'change': m['change'],
                'ret_5d': m['ret_5d'],
                'close_strength': m['close_strength'],
                'volume_ratio': m['volume_ratio'],
                'consecutive_above_ma5': m['consecutive_above_ma5'],
                'limit_up_recent': m['limit_up_recent'],
                'limit_up_count_5d': m['limit_up_count_5d'],
            }
            return 'T2', '真龙', score, details

        # --- T3 准龙判定 ---
        t3_conditions = 0
        t3_details = []

        if m['change'] >= 0.05:
            t3_conditions += 1
            t3_details.append('涨幅>5%')

        if m['close_strength'] >= 0.95:
            t3_conditions += 1
            t3_details.append('收盘强度95%+')

        if m['volume_ratio'] >= 1.2:
            t3_conditions += 1
            t3_details.append('量比>1.2')

        if m['above_ma5']:
            t3_conditions += 1
            t3_details.append('收盘>MA5')

        if m['ret_5d'] >= 0.10:
            t3_conditions += 1
            t3_details.append('5日涨幅>10%')

        if t3_conditions >= 3:
            score = 40 + min(20, t3_conditions * 3)
            details = {
                'conditions': t3_details,
                'count': t3_conditions,
                'change': m['change'],
                'ret_5d': m['ret_5d'],
                'close_strength': m['close_strength'],
                'volume_ratio': m['volume_ratio'],
                'consecutive_above_ma5': m['consecutive_above_ma5'],
                'limit_up_recent': m['limit_up_recent'],
                'limit_up_count_5d': m['limit_up_count_5d'],
            }
            return 'T3', '准龙', score, details

        # --- T4 疑似龙 ---
        score = 20 + min(20, m['change_rank_pct'] * 20)
        details = {
            'reason': '通过基础筛选但未达更高等级',
            'change': m['change'],
            'ret_5d': m['ret_5d'],
            'close_strength': m['close_strength'],
            'volume_ratio': m['volume_ratio'],
            'consecutive_above_ma5': m['consecutive_above_ma5'],
            'limit_up_recent': m['limit_up_recent'],
            'limit_up_count_5d': m['limit_up_count_5d'],
        }
        return 'T4', '疑似龙', score, details

    def get_position_pct(self, tier: str) -> float:
        """根据龙头等级返回建议仓位比例"""
        return {
            'T1': 0.40,   # 总龙重仓
            'T2': 0.25,   # 真龙标准仓
            'T3': 0.15,   # 准龙轻仓
            'T4': 0.10,   # 疑似龙试探仓
        }.get(tier, 0.10)
