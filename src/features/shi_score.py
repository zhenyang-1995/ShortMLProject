"""
"势"的量化评分器 (Shi Score Calculator)

基于彭道富思想："势在时任何利空都不怕，势不在时再多利好也是枉然"

"势" = f(趋势保护, 行情支持, 赛道景气度)
"""

from datetime import date
from typing import List, Dict, Optional
from statistics import mean


class ShiScoreCalculator:
    """
    三层"势"得分计算
    
    Layer 1: 个股趋势保护 (0-40分)
    Layer 2: 行情支持 (0-40分)  
    Layer 3: 赛道/模式景气度 (0-20分)
    
    Total: 0-100分
    """

    def __init__(self):
        pass

    def calculate(self, code: str, bars: List,
                  market_stats: Optional[Dict] = None,
                  mode_candidates_count: int = 0,
                  avg_mode_count: float = 10.0) -> Dict:
        """
        计算单只股票的"势"得分
        
        Args:
            code: 股票代码
            bars: 日线数据（已截断到目标日期）
            market_stats: 市场统计数据（来自SentimentAnalyzer）
            mode_candidates_count: 当日同模式候选股数量
            avg_mode_count: 历史平均同模式候选股数量
            
        Returns:
            {'total': float, 'trend': float, 'market': float, 'sector': float}
        """
        if len(bars) < 20:
            return {'total': 0, 'trend': 0, 'market': 0, 'sector': 0}

        today = bars[-1]

        # ==================== Layer 1: 个股趋势保护 (0-40分) ====================
        trend_score = 0

        # MA5/MA10/MA20 多头排列 (15分)
        ma5 = mean(b.close for b in bars[-5:])
        ma10 = mean(b.close for b in bars[-10:])
        ma20 = mean(b.close for b in bars[-20:])
        if ma5 > ma10 > ma20:
            trend_score += 15
        elif ma5 > ma10:
            trend_score += 8
        elif today.close > ma20:
            trend_score += 3

        # 价格创近20日新高 (10分)
        high_20 = max(b.high for b in bars[-20:])
        if today.close >= high_20 * 0.98:
            trend_score += 10
        elif today.close >= high_20 * 0.95:
            trend_score += 5

        # 近5日无一日跌幅>3% (5分)
        no_big_drop = True
        for i in range(-5, 0):
            if i - 1 >= -len(bars):
                change = (bars[i].close - bars[i - 1].close) / bars[i - 1].close
                if change < -0.03:
                    no_big_drop = False
                    break
        if no_big_drop:
            trend_score += 5

        # 价格在MA60之上 (5分)
        if len(bars) >= 60:
            ma60 = mean(b.close for b in bars[-60:])
            if today.close > ma60:
                trend_score += 5

        # 近20日最大回撤 < 10% (5分)
        if len(bars) >= 20:
            max_dd = 0
            peak = bars[-20].close
            for b in bars[-19:]:
                if b.close > peak:
                    peak = b.close
                dd = (peak - b.close) / peak if peak > 0 else 0
                if dd > max_dd:
                    max_dd = dd
            if max_dd < 0.10:
                trend_score += 5
            elif max_dd < 0.15:
                trend_score += 2

        # ==================== Layer 2: 行情支持 (0-40分) ====================
        market_score = 0

        if market_stats:
            # 上涨家数占比 (10分)
            up_ratio = market_stats.get('up_ratio', 0.5)
            if up_ratio > 0.70:
                market_score += 10
            elif up_ratio > 0.55:
                market_score += 5
            elif up_ratio > 0.45:
                market_score += 2

            # 涨停数 / 跌停数 (10分)
            limit_up = market_stats.get('limit_up_count', 0)
            limit_down = market_stats.get('limit_down_count', 0)
            if limit_down == 0 and limit_up >= 50:
                market_score += 10
            elif limit_down <= 5 and limit_up >= 30:
                market_score += 7
            elif limit_down <= 10 and limit_up >= 20:
                market_score += 4

            # 前日涨停股今日平均收益 (10分)
            prev_limit_perf = market_stats.get('prev_limit_up_perf', 0)
            if prev_limit_perf > 0.03:
                market_score += 10
            elif prev_limit_perf > 0:
                market_score += 5
            elif prev_limit_perf > -0.02:
                market_score += 2

            # 连板高度 (10分)
            max_consecutive = market_stats.get('max_consecutive', 0)
            if max_consecutive >= 5:
                market_score += 10
            elif max_consecutive >= 3:
                market_score += 7
            elif max_consecutive >= 2:
                market_score += 4

        # ==================== Layer 3: 赛道/模式景气度 (0-20分) ====================
        sector_score = 0

        # 用同模式候选股数量代理赛道景气度
        if avg_mode_count > 0:
            mode_breath = mode_candidates_count / avg_mode_count
            if mode_breath > 1.5:
                sector_score += 15
            elif mode_breath > 1.0:
                sector_score += 10
            elif mode_breath > 0.5:
                sector_score += 5

        # 当日该票所属模式的平均质量加分
        # 这里简化处理，由调用方传入更精确的数据

        total = min(100, trend_score + market_score + sector_score)

        return {
            'total': total,
            'trend': trend_score,
            'market': market_score,
            'sector': sector_score,
        }

    def get_position_pct(self, shi_total: float) -> float:
        """根据势得分返回建议仓位比例"""
        if shi_total >= 70:
            return 1.0    # 满仓
        elif shi_total >= 50:
            return 0.5    # 半仓
        elif shi_total >= 30:
            return 0.25   # 四分之一仓
        else:
            return 0.0    # 空仓

    def should_trade(self, shi_total: float) -> bool:
        """势不足时空仓"""
        return shi_total >= 30
