"""
力量型特征提取器 (Power Feature Extractor)

基于彭道富思想："好股票要用力不用艺"
真正的龙头是力量的体现，而非精巧的技巧。

特征维度：
1. 抗跌性 (Resilience): 大盘暴跌时的相对表现
2. 一致性 (Consistency): 持续输出能力
3. 气势 (Momentum Quality): 涨势的"势大力沉"程度
"""

from typing import List, Dict, Optional
from statistics import mean


class PowerFeatureExtractor:
    """提取股票的'力量型'特征"""

    def __init__(self):
        pass

    def extract(self, code: str, bars: List,
                market_bars: Optional[List] = None) -> Dict[str, float]:
        """
        提取力量型特征
        
        Args:
            code: 股票代码
            bars: 日线数据（已截断到目标日期）
            market_bars: 市场指数日线数据（可选，用于计算Beta/抗跌性）
            
        Returns:
            {
                'resilience': float,      # 抗跌性 0-1
                'consistency': float,     # 一致性 0-1
                'momentum_quality': float,# 气势 0-1
                'power_score': float,     # 综合力量得分 0-100
            }
        """
        if len(bars) < 20:
            return {
                'resilience': 0.5,
                'consistency': 0.5,
                'momentum_quality': 0.5,
                'power_score': 50.0,
            }

        today = bars[-1]

        # ==================== 1. 抗跌性 (Resilience) ====================
        # 计算近20日中，市场大跌日该股的相对表现
        resilience = self._calc_resilience(bars, market_bars)

        # ==================== 2. 一致性 (Consistency) ====================
        # 近10日阳线占比 + 惩罚大阴线
        consistency = self._calc_consistency(bars)

        # ==================== 3. 气势 (Momentum Quality) ====================
        # 涨势由实体推动而非跳空（实体大且连续）
        momentum_quality = self._calc_momentum_quality(bars)

        # ==================== 综合力量得分 ====================
        power_score = (resilience * 0.3 + consistency * 0.4 + momentum_quality * 0.3) * 100

        return {
            'resilience': resilience,
            'consistency': consistency,
            'momentum_quality': momentum_quality,
            'power_score': power_score,
        }

    def _calc_resilience(self, bars: List, market_bars: Optional[List]) -> float:
        """
        抗跌性：市场大跌时，该股跌幅是否远小于市场
        
        如果没有市场指数数据，用等权市场代理（基于已有个股的收益分布）
        这里简化：找近10日中市场跌幅最大的3天，看该股的相对表现
        """
        if len(bars) < 10:
            return 0.5

        # 计算每日涨幅
        daily_changes = []
        for i in range(1, len(bars)):
            change = (bars[i].close - bars[i - 1].close) / bars[i - 1].close
            daily_changes.append(change)

        if len(daily_changes) < 5:
            return 0.5

        # 找近10日跌幅最大的3天
        recent_changes = daily_changes[-10:]
        sorted_changes = sorted(recent_changes)
        crash_days = [c for c in sorted_changes[:3] if c < -0.01]

        if not crash_days:
            # 近10日没有大跌，中性给分
            return 0.6

        # 计算大跌日的平均相对表现
        # 由于没有市场数据，我们用"当日全部A股平均跌幅"的代理：
        # 假设市场平均跌幅 = crash_days 的平均值（本身就是该股的大跌日）
        # 这个简化有偏，但可用。更精确的做法需要传入 market_bars
        if market_bars and len(market_bars) >= len(bars):
            market_changes = []
            for i in range(1, len(market_bars)):
                mc = (market_bars[i].close - market_bars[i - 1].close) / market_bars[i - 1].close
                market_changes.append(mc)
            if len(market_changes) >= len(crash_days):
                # 找到对应日期的市场跌幅
                # 简化：直接对比近3天最低收益日
                market_recent = market_changes[-10:]
                market_crash = sorted(market_recent)[:3]
                avg_market_crash = mean(market_crash) if market_crash else -0.02
                avg_stock_crash = mean(crash_days)
                # 如果该股跌幅比市场小，抗跌性强
                relative = avg_stock_crash - avg_market_crash
                if relative > 0.02:
                    return 1.0
                elif relative > 0:
                    return 0.7
                elif relative > -0.02:
                    return 0.4
                else:
                    return 0.2

        # 无市场数据时的简化逻辑：近10日最大单日跌幅<5%给高分
        max_drop = min(recent_changes)
        if max_drop > -0.03:
            return 0.9
        elif max_drop > -0.05:
            return 0.7
        elif max_drop > -0.08:
            return 0.5
        else:
            return 0.3

    def _calc_consistency(self, bars: List) -> float:
        """
        一致性：近10日阳线占比高，且大阴线少
        """
        if len(bars) < 11:
            return 0.5

        recent = bars[-10:]
        positive_days = 0
        big_loss_days = 0

        for i in range(1, len(recent)):
            change = (recent[i].close - recent[i - 1].close) / recent[i - 1].close
            if change > 0:
                positive_days += 1
            if change < -0.05:
                big_loss_days += 1

        # 基础分：阳线占比
        score = positive_days / 10.0

        # 惩罚大阴线（每多1天大阴线，扣0.15）
        score -= big_loss_days * 0.15

        #  bonus：如果连续上涨（每日close > 前日close），额外加分
        consecutive_up = 0
        max_consecutive = 0
        for i in range(1, len(recent)):
            if recent[i].close > recent[i - 1].close:
                consecutive_up += 1
                max_consecutive = max(max_consecutive, consecutive_up)
            else:
                consecutive_up = 0
        score += max_consecutive * 0.03

        return max(0.0, min(1.0, score))

    def _calc_momentum_quality(self, bars: List) -> float:
        """
        气势：涨势由实体推动，而非跳空
        
        理想状态：
        - 每日涨幅主要由实体推动（非跳空高开）
        - 阳线实体饱满（close接近high）
        - 涨幅大但回调少
        """
        if len(bars) < 6:
            return 0.5

        recent = bars[-5:]
        body_scores = []
        gap_scores = []

        for i in range(1, len(recent)):
            prev = recent[i - 1]
            curr = recent[i]

            # 实体占比 = |close - open| / |high - low|
            hl_range = curr.high - curr.low
            body = abs(curr.close - curr.open)
            if hl_range > 0:
                body_pct = body / hl_range
            else:
                body_pct = 0
            body_scores.append(body_pct)

            # 跳空占比 = (open - prev_close) / (close - prev_close)
            total_change = curr.close - prev.close
            gap = curr.open - prev.close
            if total_change > 0:
                # 上涨日：跳空占比越小越好（说明是盘中推上去的）
                gap_ratio = gap / total_change if total_change > 0 else 0
                # 理想 gap_ratio 在 0.2-0.5 之间（有一定跳空但主要靠实体）
                if 0.1 <= gap_ratio <= 0.6:
                    gap_scores.append(1.0)
                elif gap_ratio < 0.1:
                    gap_scores.append(0.8)  # 几乎无跳空，也很好
                else:
                    gap_scores.append(0.3)  # 跳空太大，可能回补
            elif total_change < 0:
                gap_scores.append(0.5)  # 下跌日不评分
            else:
                gap_scores.append(0.5)

        avg_body = mean(body_scores) if body_scores else 0
        avg_gap = mean(gap_scores) if gap_scores else 0

        # 综合：实体饱满 + 跳空适中
        score = avg_body * 0.6 + avg_gap * 0.4

        # bonus：如果当日是涨停且实体饱满（一字板除外）
        last = recent[-1]
        prev = recent[-2] if len(recent) >= 2 else recent[-1]
        change = (last.close - prev.close) / prev.close if prev.close > 0 else 0
        if change >= 0.095 and last.close == last.high and last.open != last.close:
            score += 0.15

        return max(0.0, min(1.0, score))
