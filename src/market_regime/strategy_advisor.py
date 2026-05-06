from dataclasses import dataclass, field
from typing import List, Dict
from datetime import date
from statistics import mean
import numpy as np

from data.tdx_parser import Bar
from .analyzer import MarketRegimeAnalyzer, MarketRegime


@dataclass
class SectorStrength:
    name: str
    prefix: str
    avg_return_5d: float
    avg_return_20d: float
    limit_up_ratio: float
    ma_bull_ratio: float
    stock_count: int
    score: float = 0.0


@dataclass
class StrategyAdvice:
    date: date
    regime: str
    regime_confidence: float
    recommended_strategy: str
    strategy_reason: str
    sector_ranking: List[SectorStrength] = field(default_factory=list)
    market_summary: Dict = field(default_factory=dict)


class StrategyAdvisor:
    def __init__(self):
        self.regime_analyzer = MarketRegimeAnalyzer(top_n=200, lookback_days=5)

    def analyze(self, all_day_bars, target_date, history_days=60):
        daily_regime = self.regime_analyzer.analyze_day(all_day_bars, target_date)
        market_summary = self._calc_market_summary(all_day_bars, target_date, history_days)
        sectors = self._analyze_sectors(all_day_bars, target_date)
        strategy, reason = self._recommend_strategy(daily_regime, market_summary, sectors)
        return StrategyAdvice(
            date=target_date,
            regime=daily_regime.regime.value,
            regime_confidence=daily_regime.confidence,
            recommended_strategy=strategy,
            strategy_reason=reason,
            sector_ranking=sectors,
            market_summary=market_summary
        )

    def _calc_market_summary(self, all_day_bars, target_date, lookback=60):
        all_dates = set()
        for bars in all_day_bars.values():
            for b in bars:
                d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if d <= target_date:
                    all_dates.add(d)
        sorted_dates = sorted(all_dates)
        if len(sorted_dates) < 20:
            return {}
        recent_dates = sorted_dates[-lookback:] if len(sorted_dates) >= lookback else sorted_dates
        limit_up_ratios = []
        ma_bull_ratios = []
        daily_rets = []
        for d in recent_dates[-20:]:
            day_rets = []
            day_limit_up = 0
            day_total = 0
            day_ma_bull = 0
            for code, bars in all_day_bars.items():
                idx = None
                for i, b in enumerate(bars):
                    bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                    if bd == d:
                        idx = i
                        break
                if idx is None or idx < 20:
                    continue
                day_total += 1
                ret_1d = (bars[idx].close - bars[idx-1].close) / bars[idx-1].close
                day_rets.append(ret_1d)
                limit_pct = 0.20 if code.startswith(("300", "688")) else 0.10
                if ret_1d >= limit_pct - 0.001:
                    day_limit_up += 1
                closes = [b.close for b in bars[idx-19:idx+1]]
                ma5 = mean(closes[-5:])
                ma10 = mean(closes[-10:])
                ma20 = mean(closes)
                if bars[idx].close > ma5 > ma10 > ma20:
                    day_ma_bull += 1
            if day_total > 0:
                limit_up_ratios.append(day_limit_up / day_total)
                ma_bull_ratios.append(day_ma_bull / day_total)
            if day_rets:
                daily_rets.append(mean(day_rets))
        ret_20d_list = []
        for code, bars in all_day_bars.items():
            idx = None
            for i, b in enumerate(bars):
                bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if bd == target_date:
                    idx = i
                    break
            if idx is not None and idx >= 20:
                ret_20d = (bars[idx].close - bars[idx-20].close) / bars[idx-20].close
                ret_20d_list.append(ret_20d)
        return {
            '20d_return_median': float(np.median(ret_20d_list)) if ret_20d_list else 0.0,
            '20d_return_mean': float(mean(ret_20d_list)) if ret_20d_list else 0.0,
            'avg_limit_up_ratio': float(mean(limit_up_ratios)) if limit_up_ratios else 0.0,
            'avg_ma_bull_ratio': float(mean(ma_bull_ratios)) if ma_bull_ratios else 0.0,
            'daily_return_volatility': float(np.std(daily_rets)) if len(daily_rets) > 1 else 0.0,
        }

    def _analyze_sectors(self, all_day_bars, target_date):
        sector_map = {
            'sh_main': ('60', 'Shanghai Main'),
            'sz_main': ('00', 'Shenzhen Main'),
            'cy': ('30', 'ChiNext'),
            'kc': ('68', 'STAR Market'),
        }
        sectors = []
        for key, (prefix, name) in sector_map.items():
            stocks = [(c, b) for c, b in all_day_bars.items() if c.startswith(prefix)]
            if len(stocks) < 10:
                continue
            rets_5d = []
            rets_20d = []
            limit_up_count = 0
            ma_bull_count = 0
            for code, bars in stocks:
                idx = None
                for i, b in enumerate(bars):
                    bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                    if bd == target_date:
                        idx = i
                        break
                if idx is None or idx < 20:
                    continue
                ret_5d = (bars[idx].close - bars[idx-5].close) / bars[idx-5].close
                ret_20d = (bars[idx].close - bars[idx-20].close) / bars[idx-20].close
                rets_5d.append(ret_5d)
                rets_20d.append(ret_20d)
                limit_pct = 0.20 if prefix in ('30', '68') else 0.10
                ret_1d = (bars[idx].close - bars[idx-1].close) / bars[idx-1].close
                if ret_1d >= limit_pct - 0.001:
                    limit_up_count += 1
                closes = [b.close for b in bars[idx-19:idx+1]]
                ma5 = mean(closes[-5:])
                ma10 = mean(closes[-10:])
                ma20 = mean(closes)
                if bars[idx].close > ma5 > ma10 > ma20:
                    ma_bull_count += 1
            total = len(rets_5d)
            if total < 10:
                continue
            avg_ret_5d = mean(rets_5d)
            avg_ret_20d = mean(rets_20d)
            limit_up_ratio = limit_up_count / total
            ma_bull_ratio = ma_bull_count / total
            score = (avg_ret_5d * 100) + (avg_ret_20d * 50) + (limit_up_ratio * 200) + (ma_bull_ratio * 50)
            sectors.append(SectorStrength(
                name=name, prefix=prefix, avg_return_5d=avg_ret_5d,
                avg_return_20d=avg_ret_20d, limit_up_ratio=limit_up_ratio,
                ma_bull_ratio=ma_bull_ratio, stock_count=total, score=score
            ))
        sectors.sort(key=lambda x: x.score, reverse=True)
        return sectors

    def _recommend_strategy(self, daily_regime, market_summary, sectors):
        ret_20d_median = market_summary.get('20d_return_median', 0)
        avg_limit_up = market_summary.get('avg_limit_up_ratio', 0)
        avg_ma_bull = market_summary.get('avg_ma_bull_ratio', 0)
        volatility = market_summary.get('daily_return_volatility', 0)
        regime_type = daily_regime.regime
        if ret_20d_median < -0.10 or avg_limit_up < 0.005:
            return 'cash', 'Extreme weak: 20d return %.1f%%, limit-up %.1f%% -> CASH' % (ret_20d_median*100, avg_limit_up*100)
        if ret_20d_median > 0.05 and avg_limit_up > 0.02 and avg_ma_bull > 0.40:
            return 'classic', 'Bull confirmed: 20d return %.1f%%, limit-up %.1f%% -> Classic' % (ret_20d_median*100, avg_limit_up*100)
        if regime_type in (MarketRegime.TREND_RALLY, MarketRegime.WEAK_MARKET):
            return 'enhanced_base', 'Trend/Weak market -> Enhanced Base (verified +5.92%)'
        if volatility > 0.015 or regime_type == MarketRegime.CHOPPY_MARKET:
            return 'enhanced_veto', 'Choppy market -> Enhanced Veto for drawdown control'
        return 'enhanced_base', 'Default -> Enhanced Base balanced strategy'
