"""
五维评分体系 (Five-Dimension Scorer)

将强势股评分从15分制8条门槛重构为五维动态权重体系：
1. 价格 (Price): 涨幅、开盘gap、收盘强度
2. 量能 (Volume): 量比、成交额、换手率
3. 结构 (Structure): K线形态、MA排列、上影线、连续>MA5
4. 地位 (Status): 全市场排名、涨停时间、近期涨幅排名
5. 情绪 (Emotion): 市场情绪、模式景气度

为动态权重Grid Search提供基础评分模块。
"""

from typing import List, Dict, Optional
from datetime import date
from statistics import mean
import numpy as np


def _get_limit_up_pct(code: str) -> float:
    """根据股票代码返回涨停阈值（创业板/科创板20%，北交所30%，其余10%）"""
    if code.startswith('30') or code.startswith('68'):
        return 0.195
    if code.startswith('8') or code.startswith('9'):
        return 0.295
    return 0.095


class FiveDimensionScorer:
    """
    五维强势股评分器
    
    每维原始分 0-100，通过权重加权得到总分 0-100。
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """
        Args:
            weights: 五维权重，如 {'price': 25, 'volume': 25, 'structure': 20, 'status': 20, 'emotion': 10}
                     若未提供，使用默认固定权重
        """
        self.weights = weights or {
            'price': 25,
            'volume': 25,
            'structure': 20,
            'status': 20,
            'emotion': 10,
        }
        # 归一化权重
        total = sum(self.weights.values())
        self.norm_weights = {k: v / total for k, v in self.weights.items()}

    def score(self, code: str, bars: List,
              target_date: Optional[date] = None,
              market_stats: Optional[Dict] = None,
              cross_section: Optional[Dict] = None) -> Dict:
        """
        对单只股票进行五维评分
        
        Args:
            code: 股票代码
            bars: 日线数据
            target_date: 目标日期（用于截断）
            market_stats: 市场统计数据
            cross_section: 全市场截面指标（用于地位评分）
            
        Returns:
            {
                'total': float,           # 总分 0-100
                'price': float,           # 价格维度 0-100
                'volume': float,          # 量能维度 0-100
                'structure': float,       # 结构维度 0-100
                'status': float,          # 地位维度 0-100
                'emotion': float,         # 情绪维度 0-100
            }
        """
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
            return {'total': 0, 'price': 0, 'volume': 0, 'structure': 0, 'status': 0, 'emotion': 0}

        today = bars[-1]
        yesterday = bars[-2] if len(bars) >= 2 else today

        # ==================== 1. 价格维度 (0-100) ====================
        price_score = 0
        change = (today.close - yesterday.close) / yesterday.close if yesterday.close > 0 else 0
        open_gap = (today.open - yesterday.close) / yesterday.close if yesterday.close > 0 else 0
        close_strength = today.close / today.high if today.high > 0 else 0

        limit_up_pct = _get_limit_up_pct(code)
        if change >= limit_up_pct:
            price_score += 40  # 涨停
        elif change >= limit_up_pct * 0.74:
            price_score += 30
        elif change >= limit_up_pct * 0.53:
            price_score += 20
        elif change >= limit_up_pct * 0.32:
            price_score += 10

        if open_gap >= 0.05:
            price_score += 20  # 高开5%+
        elif open_gap >= 0.02:
            price_score += 10

        if close_strength >= 0.99:
            price_score += 20  # 收盘接近最高
        elif close_strength >= 0.95:
            price_score += 10

        if today.close == today.high and change > 0:
            price_score += 20  # 光头阳线

        price_score = min(100, price_score)

        # ==================== 2. 量能维度 (0-100) ====================
        volume_score = 0
        avg_vol_20 = mean(b.vol for b in bars[-20:])
        volume_ratio = today.vol / avg_vol_20 if avg_vol_20 > 0 else 1.0
        amount = today.amount

        if volume_ratio >= 3.0:
            volume_score += 40
        elif volume_ratio >= 2.0:
            volume_score += 30
        elif volume_ratio >= 1.5:
            volume_score += 20
        elif volume_ratio >= 1.2:
            volume_score += 10

        if amount >= 1_000_000_000:  # 10亿
            volume_score += 30
        elif amount >= 500_000_000:
            volume_score += 20
        elif amount >= 100_000_000:
            volume_score += 10

        # 换手率代理（成交额/假设流通市值50亿）
        turnover = amount / 5_000_000_000
        if 0.02 < turnover < 0.30:
            volume_score += 10
        elif turnover >= 0.30:
            volume_score += 5  # 过高换手扣分少

        volume_score = min(100, volume_score)

        # ==================== 3. 结构维度 (0-100) ====================
        structure_score = 0
        ma5 = mean(b.close for b in bars[-5:])
        ma10 = mean(b.close for b in bars[-10:])
        ma20 = mean(b.close for b in bars[-20:])
        ma_bull = (today.close > ma5 > ma10 > ma20)

        if ma_bull:
            structure_score += 30
        elif today.close > ma5 > ma10:
            structure_score += 20
        elif today.close > ma5:
            structure_score += 10

        # 连续在5日线上天数
        consecutive = 0
        for j in range(len(bars) - 1, max(-1, len(bars) - 21), -1):
            window = bars[max(0, j - 4):j + 1]
            ma5_j = mean(b.close for b in window)
            if bars[j].close > ma5_j:
                consecutive += 1
            else:
                break
        if consecutive >= 5:
            structure_score += 20
        elif consecutive >= 3:
            structure_score += 10

        # 上影线控制
        upper_shadow = (today.high - today.close) / today.close if today.close > 0 else 0
        if upper_shadow <= 0.01:
            structure_score += 15
        elif upper_shadow <= 0.03:
            structure_score += 10

        # 近5日无大阴线
        no_big_drop = True
        for i in range(-5, 0):
            if i - 1 >= -len(bars):
                c = (bars[i].close - bars[i - 1].close) / bars[i - 1].close
                if c < -0.05:
                    no_big_drop = False
                    break
        if no_big_drop:
            structure_score += 10

        structure_score = min(100, structure_score)

        # ==================== 4. 地位维度 (0-100) ====================
        status_score = 0
        if cross_section and code in cross_section:
            cs = cross_section[code]
            change_rank = cs.get('change_rank_pct', 0.5)
            amount_rank = cs.get('amount_rank_pct', 0.5)
            ret5_rank = cs.get('ret5_rank_pct', 0.5)

            status_score += change_rank * 40
            status_score += amount_rank * 20
            status_score += ret5_rank * 20

        # 涨停时间代理（开盘gap越大，越早涨停概率越高）
        if open_gap >= 0.05:
            status_score += 20
        elif open_gap >= 0.03:
            status_score += 10

        status_score = min(100, status_score)

        # ==================== 5. 情绪维度 (0-100) ====================
        emotion_score = 0
        if market_stats:
            up_ratio = market_stats.get('up_ratio', 0.5)
            limit_up = market_stats.get('limit_up_count', 0)
            limit_down = market_stats.get('limit_down_count', 0)

            if up_ratio > 0.60:
                emotion_score += 30
            elif up_ratio > 0.50:
                emotion_score += 20

            if limit_down == 0 and limit_up > 30:
                emotion_score += 30
            elif limit_down < 10 and limit_up > 20:
                emotion_score += 20

            prev_limit = market_stats.get('prev_limit_up_perf', 0)
            if prev_limit > 0.02:
                emotion_score += 20
            elif prev_limit > 0:
                emotion_score += 10

        emotion_score = min(100, emotion_score)

        # ==================== 加权总分 ====================
        total = (
            price_score * self.norm_weights['price'] +
            volume_score * self.norm_weights['volume'] +
            structure_score * self.norm_weights['structure'] +
            status_score * self.norm_weights['status'] +
            emotion_score * self.norm_weights['emotion']
        )

        return {
            'total': total,
            'price': price_score,
            'volume': volume_score,
            'structure': structure_score,
            'status': status_score,
            'emotion': emotion_score,
        }

    def set_weights(self, weights: Dict[str, float]):
        """动态调整权重"""
        self.weights = weights
        total = sum(weights.values())
        self.norm_weights = {k: v / total for k, v in weights.items()}
