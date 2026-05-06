"""
Strong Stock Scorer - 强势股分级评分系统

基于文档第6章：强势股筛选与弱势股排除
采用15分制弹性门槛，>=10分通过
"""

from dataclasses import dataclass, field
from datetime import date
from typing import List, Dict, Optional, Tuple
from statistics import mean


@dataclass
class ScoreResult:
    """评分结果"""
    code: str
    score: int                      # 总分 (0-15)
    passed: bool                    # 是否通过 (>=10)
    checks: Dict[str, int] = field(default_factory=dict)  # 各条得分明细
    details: Dict[str, any] = field(default_factory=dict)  # 原始值


class StockScorer:
    """
    强势股分级评分器 (L1: 固定权重基线)
    
    8条门槛，满分15分，>=10分通过
    """
    
    # 阈值参数
    MIN_PRICE_CHANGE_PCT = 0.03     # 涨幅门槛 3%
    MIN_PRICE_CHANGE_WEAK = 0.015   # 弱门槛 1.5%
    
    VOLUME_RATIO_THRESHOLD = 1.2    # 成交量 > 20日均量 × 1.2
    VOLUME_RATIO_WEAK = 1.0         # 弱门槛 > 1.0倍
    
    AMOUNT_THRESHOLD = 100_000_000  # 成交额 > 1亿
    AMOUNT_WEAK = 50_000_000        # 弱门槛 > 5000万
    
    CLOSE_STRENGTH_THRESHOLD = 0.97 # 收盘/最高 > 0.97
    CLOSE_STRENGTH_WEAK = 0.93      # 弱门槛 > 0.93
    
    TURNOVER_MIN = 0.02             # 换手率 > 2%
    TURNOVER_MAX = 0.30             # 换手率 < 30%
    
    ACTIVITY_THRESHOLD = 0.05       # 近5日至少1日涨幅 > 5%
    
    def __init__(self):
        pass
    
    def score_stock(self, code: str, bars: List, sector_bars: List,
                    target_date: Optional[date] = None,
                    sector_code: Optional[str] = None) -> ScoreResult:
        """
        对单只股票进行分级评分
        
        Args:
            code: 股票代码
            bars: 该股票的日线数据列表（按日期升序）
            sector_bars: 所属板块的日线数据列表
            target_date: 目标日期（用于避免未来函数）
            sector_code: 板块代码
        
        Returns:
            ScoreResult
        """
        if len(bars) < 20:
            return ScoreResult(code=code, score=0, passed=False,
                             details={'error': 'Insufficient data'})
        
        # 如果指定了 target_date，截断数据到该日期（防止未来函数泄露）
        if target_date is not None:
            truncated = []
            for b in bars:
                d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if d <= target_date:
                    truncated.append(b)
                else:
                    break
            if len(truncated) < 20:
                return ScoreResult(code=code, score=0, passed=False,
                                 details={'error': 'Insufficient data after truncation'})
            bars = truncated
            if sector_bars:
                sector_truncated = []
                for b in sector_bars:
                    d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                    if d <= target_date:
                        sector_truncated.append(b)
                    else:
                        break
                sector_bars = sector_truncated
        
        today = bars[-1]          # 今日bar
        yesterday = bars[-2] if len(bars) >= 2 else today
        
        score = 0
        checks = {}
        details = {}
        
        # --- 1. 价格门槛：当日涨幅 > 3% (3分) ---
        price_change = (today.close - yesterday.close) / yesterday.close
        details['price_change'] = price_change
        if price_change > self.MIN_PRICE_CHANGE_PCT:
            score += 3
            checks['price_change'] = 3
        elif price_change > self.MIN_PRICE_CHANGE_WEAK:
            score += 1
            checks['price_change'] = 1
        else:
            checks['price_change'] = 0
        
        # --- 2. 量能门槛：当日成交量 > 近20日均量 × 1.2 (3分) ---
        avg_vol_20 = mean(b.vol for b in bars[-20:])
        volume_ratio = today.vol / avg_vol_20 if avg_vol_20 > 0 else 0
        details['volume_ratio'] = volume_ratio
        if volume_ratio > self.VOLUME_RATIO_THRESHOLD:
            score += 3
            checks['volume_ratio'] = 3
        elif volume_ratio > self.VOLUME_RATIO_WEAK:
            score += 1
            checks['volume_ratio'] = 1
        else:
            checks['volume_ratio'] = 0
        
        # --- 3. 流动性门槛：当日成交额 > 1亿 (2分) ---
        amount = today.amount
        details['amount'] = amount
        if amount > self.AMOUNT_THRESHOLD:
            score += 2
            checks['amount'] = 2
        elif amount > self.AMOUNT_WEAK:
            score += 1
            checks['amount'] = 1
        else:
            checks['amount'] = 0
        
        # --- 4. 收盘强度：收盘/最高 > 0.97 (2分) ---
        close_strength = today.close / today.high if today.high > 0 else 0
        details['close_strength'] = close_strength
        if close_strength > self.CLOSE_STRENGTH_THRESHOLD:
            score += 2
            checks['close_strength'] = 2
        elif close_strength > self.CLOSE_STRENGTH_WEAK:
            score += 1
            checks['close_strength'] = 1
        else:
            checks['close_strength'] = 0
        
        # --- 5. 趋势门槛：价格 > 5日均线 (1分) ---
        ma5 = mean(b.close for b in bars[-5:])
        details['ma5'] = ma5
        if today.close > ma5:
            score += 1
            checks['trend'] = 1
        else:
            checks['trend'] = 0
        
        # --- 6. 换手率门槛：2% < 换手率 < 30% (1分) ---
        # 换手率 = 成交量 / 流通股本（需要外部数据，这里用成交额/市值近似或跳过）
        # 简化：用成交量/成交额反推或标记为需要外部数据
        turnover = self._estimate_turnover(today)
        details['turnover'] = turnover
        if self.TURNOVER_MIN < turnover < self.TURNOVER_MAX:
            score += 1
            checks['turnover'] = 1
        else:
            checks['turnover'] = 0
        
        # --- 7. 活跃度门槛：近5日至少1日涨幅 > 5% (1分) ---
        activity = False
        for b in bars[-5:]:
            # 需要前一日收盘价来计算涨幅
            idx = bars.index(b)
            if idx > 0:
                change = (b.close - bars[idx-1].close) / bars[idx-1].close
                if change > self.ACTIVITY_THRESHOLD:
                    activity = True
                    break
        details['activity'] = activity
        if activity:
            score += 1
            checks['activity'] = 1
        else:
            checks['activity'] = 0
        
        # --- 8. 相对强势门槛：个股涨幅 > 所属板块涨幅 (2分) ---
        sector_change = 0.0
        if len(sector_bars) >= 2:
            sector_change = (sector_bars[-1].close - sector_bars[-2].close) / sector_bars[-2].close
        
        details['sector_change'] = sector_change
        details['relative_change'] = price_change - sector_change
        
        if price_change > sector_change:
            score += 2
            checks['relative'] = 2
        elif price_change > sector_change * 0.8:
            score += 1
            checks['relative'] = 1
        else:
            checks['relative'] = 0
        
        return ScoreResult(
            code=code,
            score=score,
            passed=(score >= 10),
            checks=checks,
            details=details
        )
    
    def batch_score(self, all_bars: Dict[str, List],
                    sector_map: Dict[str, str],
                    sector_bars: Dict[str, List]) -> List[ScoreResult]:
        """
        批量评分
        
        Args:
            all_bars: {code: [Bar, ...]}
            sector_map: {code: sector_code}
            sector_bars: {sector_code: [Bar, ...]}
        
        Returns:
            通过的ScoreResult列表（按评分降序）
        """
        results = []
        for code, bars in all_bars.items():
            sector_code = sector_map.get(code)
            sector_bar_list = sector_bars.get(sector_code, [])
            result = self.score_stock(code, bars, sector_bar_list, sector_code)
            if result.passed:
                results.append(result)
        
        # 按评分降序排列
        results.sort(key=lambda r: r.score, reverse=True)
        return results
    
    def _estimate_turnover(self, bar) -> float:
        """
        估算换手率
        
        由于通达信日线数据不包含流通股本，这里用近似方法：
        换手率 ≈ 成交额 / (收盘价 × 流通股本)
        
        简化：暂时返回一个占位值，实际使用时需要接入流通股本数据
        """
        # TODO: 接入流通股本数据后实现准确计算
        # 临时方案：根据成交额和收盘价估算（假设流通市值约50亿）
        estimated_cap = 5_000_000_000  # 50亿
        turnover = bar.amount / estimated_cap
        return turnover


class WeakStockFilter:
    """
    弱势股Kill List - 10条即时淘汰规则
    
    参考文档第6章
    """
    
    @staticmethod
    def should_eliminate(code: str, bars: List, target_date: Optional[date] = None) -> Tuple[bool, str]:
        """
        判断股票是否应被即时淘汰
        
        Args:
            code: 股票代码
            bars: 日线数据列表
            target_date: 目标日期（用于避免未来函数）
        
        Returns:
            (should_eliminate, reason)
        """
        if len(bars) < 5:
            return True, '数据不足5日'
        
        # 如果指定了 target_date，截断数据到该日期
        if target_date is not None:
            truncated = []
            for b in bars:
                d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if d <= target_date:
                    truncated.append(b)
                else:
                    break
            if len(truncated) < 5:
                return True, '数据不足5日（截断后）'
            bars = truncated
        
        today = bars[-1]
        
        # 1. 无量股：成交额 < 3000万
        if today.amount < 30_000_000:
            return True, '成交额<3000万'
        
        # 2. 无波动股：近5日最高/最低 < 1.03
        recent_high = max(b.high for b in bars[-5:])
        recent_low = min(b.low for b in bars[-5:])
        if recent_high / recent_low < 1.03:
            return True, '近5日波动<3%'
        
        # 3. 僵尸股：换手率 < 0.5%
        # TODO: 需要流通股本数据
        
        # 4. 下降趋势：价格 < MA20 且 MA20斜率 < 0
        if len(bars) >= 20:
            ma20 = mean(b.close for b in bars[-20:])
            ma20_prev = mean(b.close for b in bars[-21:-1])
            if today.close < ma20 and ma20 < ma20_prev:
                return True, '跌破MA20且下行'
        
        # 5. 长上影线：上影线 > 3% 且 收盘/最高 < 0.95
        upper_shadow = (today.high - today.close) / today.close
        if upper_shadow > 0.03 and today.close / today.high < 0.95:
            return True, '长上影线抛压大'
        
        # 6. 缩量阴跌：连续3日下跌且成交量递减
        if len(bars) >= 3:
            d1 = bars[-3]
            d2 = bars[-2]
            d3 = bars[-1]
            if d1.close > d2.close > d3.close and d1.vol > d2.vol > d3.vol:
                return True, '缩量阴跌3日'
        
        # 7. 一字跌停：开盘=收盘=最低 且 跌停
        # 简化判断
        if today.open == today.close == today.low:
            return True, '一字跌停'
        
        # 8. 巨量滞涨：成交量>3倍均量 但 涨幅<1%
        if len(bars) >= 20:
            avg_vol = mean(b.vol for b in bars[-20:])
            if today.vol > avg_vol * 3:
                change = (today.close - bars[-2].close) / bars[-2].close
                if change < 0.01:
                    return True, '巨量滞涨'
        
        # 9. 板块退潮：个股所在板块连续2日下跌（需要外部传入板块数据）
        # TODO: 需要板块数据
        
        # 10. 监管风险：近期有问询函/关注函（需要外部数据源）
        # TODO: 需要监管数据
        
        return False, ''
