"""
Risk Advisor - Post-Selection Risk Assessment

Provides risk warnings after stock selection without interfering with trades.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import date, timedelta
from collections import deque
import numpy as np

from backtest.engine import Signal


@dataclass
class RiskAssessment:
    """Risk assessment for a single trading day"""
    date: date
    overall_risk: str = 'MEDIUM'      # LOW / MEDIUM / HIGH / EXTREME
    risk_score: float = 0.0           # 0-100, higher = riskier
    
    # Market-level risks
    market_breadth: str = ''          # Bullish / Neutral / Bearish
    market_breadth_score: float = 0.0 # % of stocks positive
    volatility_regime: str = ''       # Low / Normal / High
    recent_volatility: float = 0.0
    
    # Strategy-level risks
    strategy_drawdown: float = 0.0    # Current drawdown from peak
    recent_performance: float = 0.0   # Last 5-day return of strategy
    consecutive_losses: int = 0       # Recent consecutive losing signals
    
    # Factor-level risks
    factor_stability: str = ''        # Stable / Unstable
    dominant_factor: str = ''         # Which factor is driving selection
    factor_concentration: float = 0.0 # How concentrated are factor weights
    
    # Position-level risks
    holding_count: int = 0            # Current open positions
    holding_exposure: float = 0.0     # % of capital deployed
    avg_position_pnl: float = 0.0     # Average unrealized P&L
    
    # Warnings
    warnings: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)


class RiskAdvisor:
    """
    Provides risk assessment after stock selection.
    
    Usage:
        advisor = RiskAdvisor()
        assessment = advisor.assess(signals, all_day_bars, portfolio_state, date)
    """
    
    def __init__(self, lookback_days: int = 10):
        self.lookback_days = lookback_days
        self.signal_history = deque(maxlen=100)
        self.pnl_history = deque(maxlen=50)
    
    def assess(self, selected_signals: List[Signal],
               all_day_bars: Dict[str, List],
               current_positions: Dict[str, Dict],
               portfolio_value: float,
               portfolio_peak: float,
               trading_date: date) -> RiskAssessment:
        """
        Assess risk for the current trading day
        
        Args:
            selected_signals: Today's selected signals (before execution)
            all_day_bars: All stock daily bars
            current_positions: Current open positions {code: {shares, avg_cost}}
            portfolio_value: Current portfolio total value
            portfolio_peak: Historical peak portfolio value
            trading_date: Current date
        
        Returns:
            RiskAssessment
        """
        assessment = RiskAssessment(date=trading_date)
        
        # 1. Market-level assessment
        self._assess_market(assessment, all_day_bars, trading_date)
        
        # 2. Strategy-level assessment
        self._assess_strategy(assessment, portfolio_value, portfolio_peak)
        
        # 3. Factor-level assessment
        self._assess_factors(assessment, selected_signals)
        
        # 4. Position-level assessment
        self._assess_positions(assessment, current_positions, all_day_bars, trading_date)
        
        # 5. Generate warnings and overall risk rating
        self._generate_warnings(assessment)
        self._calculate_overall_risk(assessment)
        
        return assessment
    
    def _assess_market(self, assessment: RiskAssessment,
                        all_day_bars: Dict[str, List], trading_date: date):
        """Assess current market conditions"""
        positive = 0
        total = 0
        daily_returns = []
        
        for code, bars in all_day_bars.items():
            idx = self._find_index(bars, trading_date)
            if idx > 0:
                prev_close = bars[idx - 1].close
                curr_close = bars[idx].close
                if prev_close > 0:
                    day_ret = (curr_close - prev_close) / prev_close
                    daily_returns.append(day_ret)
                    if day_ret > 0:
                        positive += 1
                    total += 1
        
        if total > 0:
            assessment.market_breadth_score = positive / total
            if assessment.market_breadth_score >= 0.55:
                assessment.market_breadth = 'Bullish'
            elif assessment.market_breadth_score <= 0.40:
                assessment.market_breadth = 'Bearish'
            else:
                assessment.market_breadth = 'Neutral'
        
        # Volatility (median absolute deviation of daily returns)
        if len(daily_returns) > 10:
            median_ret = np.median(daily_returns)
            mad = np.median([abs(r - median_ret) for r in daily_returns])
            assessment.recent_volatility = mad * 1.4826  # Convert MAD to std approx
            
            if assessment.recent_volatility < 0.008:
                assessment.volatility_regime = 'Low'
            elif assessment.recent_volatility > 0.02:
                assessment.volatility_regime = 'High'
            else:
                assessment.volatility_regime = 'Normal'
    
    def _assess_strategy(self, assessment: RiskAssessment,
                          portfolio_value: float, portfolio_peak: float):
        """Assess strategy-level risks"""
        if portfolio_peak > 0:
            assessment.strategy_drawdown = (portfolio_peak - portfolio_value) / portfolio_peak
        
        # Recent performance (last 5 signals)
        recent_pnls = list(self.pnl_history)[-5:]
        if recent_pnls:
            assessment.recent_performance = sum(recent_pnls) / len(recent_pnls)
        
        # Count consecutive losses
        consecutive = 0
        for pnl in reversed(list(self.pnl_history)):
            if pnl < 0:
                consecutive += 1
            else:
                break
        assessment.consecutive_losses = consecutive
    
    def _assess_factors(self, assessment: RiskAssessment, signals: List[Signal]):
        """Assess factor-level risks from selected signals"""
        if not signals:
            return
        
        # Check if signals are concentrated in certain patterns
        score_variance = np.var([s.score for s in signals]) if len(signals) > 1 else 0
        avg_score = np.mean([s.score for s in signals])
        
        # High concentration = all signals have similar scores (one factor dominating)
        if score_variance < 10 and avg_score > 50:
            assessment.factor_concentration = 0.8
            assessment.factor_stability = 'Concentrated'
        elif score_variance > 50:
            assessment.factor_concentration = 0.3
            assessment.factor_stability = 'Diversified'
        else:
            assessment.factor_concentration = 0.5
            assessment.factor_stability = 'Normal'
        
        # Identify dominant factor from signal characteristics
        # (This is a simplified version - in practice would use actual factor exposures)
        if avg_score > 80:
            assessment.dominant_factor = 'High Momentum'
        elif avg_score > 50:
            assessment.dominant_factor = 'Medium Momentum'
        else:
            assessment.dominant_factor = 'Mixed'
    
    def _assess_positions(self, assessment: RiskAssessment,
                          current_positions: Dict[str, Dict],
                          all_day_bars: Dict[str, List],
                          trading_date: date):
        """Assess current position risks"""
        assessment.holding_count = len(current_positions)
        
        if not current_positions:
            assessment.holding_exposure = 0.0
            assessment.avg_position_pnl = 0.0
            return
        
        total_exposure = 0.0
        total_pnl = 0.0
        
        for code, pos in current_positions.items():
            bars = all_day_bars.get(code, [])
            bar = self._get_bar(bars, trading_date)
            if bar:
                exposure = pos['shares'] * bar.close
                total_exposure += exposure
                pnl = (bar.close - pos['avg_cost']) / pos['avg_cost']
                total_pnl += pnl
        
        # Note: portfolio_value would be needed for accurate exposure %
        # Using a placeholder calculation
        assessment.avg_position_pnl = total_pnl / len(current_positions) if current_positions else 0
    
    def _generate_warnings(self, assessment: RiskAssessment):
        """Generate specific warnings based on assessment"""
        warnings = []
        suggestions = []
        
        # Market breadth warning
        if assessment.market_breadth == 'Bearish':
            warnings.append(f"⚠️ 市场情绪低迷：仅{assessment.market_breadth_score*100:.0f}%股票上涨")
            suggestions.append("建议：降低仓位至30%或空仓观望")
        elif assessment.market_breadth == 'Neutral' and assessment.volatility_regime == 'High':
            warnings.append("⚠️ 市场震荡加剧，波动率偏高")
            suggestions.append("建议：减少开仓数量，等待方向明确")
        
        # Drawdown warning
        if assessment.strategy_drawdown > 0.05:
            warnings.append(f"⚠️ 策略回撤较大：当前回撤{assessment.strategy_drawdown*100:.1f}%")
            suggestions.append("建议：暂停新增仓位，优先处理亏损持仓")
        elif assessment.strategy_drawdown > 0.03:
            warnings.append(f"⚡ 策略出现回撤：{assessment.strategy_drawdown*100:.1f}%")
            suggestions.append("建议：降低单票仓位至15%")
        
        # Consecutive losses
        if assessment.consecutive_losses >= 3:
            warnings.append(f"⚠️ 连续{assessment.consecutive_losses}笔信号亏损")
            suggestions.append("建议：暂停1-2天，观察策略是否失效")
        elif assessment.consecutive_losses >= 2:
            warnings.append(f"⚡ 连续{assessment.consecutive_losses}笔信号亏损")
        
        # Volatility warning
        if assessment.volatility_regime == 'High':
            warnings.append("⚠️ 市场波动率处于高位")
            suggestions.append("建议：扩大止损幅度，或降低仓位")
        
        # Factor concentration
        if assessment.factor_stability == 'Concentrated':
            warnings.append("⚠️ 选股因子高度集中，策略暴露于单一风格")
            suggestions.append("建议：关注因子是否开始失效")
        
        # Position-level
        if assessment.holding_count >= 5:
            warnings.append(f"⚡ 当前持仓{assessment.holding_count}只，接近上限")
        
        if assessment.avg_position_pnl < -0.05:
            warnings.append(f"⚠️ 平均持仓亏损{abs(assessment.avg_position_pnl)*100:.1f}%")
            suggestions.append("建议：考虑减仓或止损")
        
        assessment.warnings = warnings
        assessment.suggestions = suggestions
    
    def _calculate_overall_risk(self, assessment: RiskAssessment):
        """Calculate overall risk score and rating"""
        score = 0.0
        
        # Market breadth (0-20)
        if assessment.market_breadth == 'Bearish':
            score += 20
        elif assessment.market_breadth == 'Neutral':
            score += 10
        
        # Volatility (0-20)
        if assessment.volatility_regime == 'High':
            score += 20
        elif assessment.volatility_regime == 'Normal':
            score += 10
        
        # Drawdown (0-25)
        score += min(25, assessment.strategy_drawdown * 300)
        
        # Consecutive losses (0-15)
        score += assessment.consecutive_losses * 5
        
        # Factor concentration (0-10)
        score += assessment.factor_concentration * 10
        
        # Position P&L (0-10)
        if assessment.avg_position_pnl < -0.10:
            score += 10
        elif assessment.avg_position_pnl < -0.05:
            score += 5
        
        assessment.risk_score = score
        
        if score >= 60:
            assessment.overall_risk = 'EXTREME'
        elif score >= 40:
            assessment.overall_risk = 'HIGH'
        elif score >= 20:
            assessment.overall_risk = 'MEDIUM'
        else:
            assessment.overall_risk = 'LOW'
    
    def record_signal_result(self, signal_date: date, pnl: float):
        """Record signal result for future risk assessment"""
        self.pnl_history.append(pnl)
    
    @staticmethod
    def _find_index(bars, trading_date: date) -> int:
        for i, b in enumerate(bars):
            bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if bd == trading_date:
                return i
        return -1
    
    @staticmethod
    def _get_bar(bars, trading_date: date):
        for b in bars:
            bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if bd == trading_date:
                return b
        return None


def format_risk_report(assessment: RiskAssessment) -> str:
    """Format risk assessment as a readable report"""
    risk_emoji = {
        'LOW': '🟢',
        'MEDIUM': '🟡',
        'HIGH': '🔴',
        'EXTREME': '⛔'
    }
    
    lines = []
    lines.append("=" * 60)
    lines.append(f"📊 风险评估报告 - {assessment.date}")
    lines.append("=" * 60)
    lines.append(f"综合风险等级: {risk_emoji.get(assessment.overall_risk, '⚪')} {assessment.overall_risk} (评分: {assessment.risk_score:.0f}/100)")
    lines.append("")
    
    lines.append("【市场环境】")
    lines.append(f"  市场情绪: {assessment.market_breadth} ({assessment.market_breadth_score*100:.0f}%股票上涨)")
    lines.append(f"  波动率: {assessment.volatility_regime} ({assessment.recent_volatility*100:.2f}%)")
    lines.append("")
    
    lines.append("【策略状态】")
    if assessment.strategy_drawdown > 0:
        lines.append(f"  当前回撤: {assessment.strategy_drawdown*100:.1f}%")
    else:
        lines.append(f"  当前回撤: 0.0% (处于新高)")
    lines.append(f"  近期表现(5信号): {assessment.recent_performance*100:+.2f}%")
    lines.append(f"  连续亏损: {assessment.consecutive_losses}笔")
    lines.append("")
    
    lines.append("【因子状态】")
    lines.append(f"  主导因子: {assessment.dominant_factor}")
    lines.append(f"  因子集中度: {assessment.factor_stability}")
    lines.append("")
    
    if assessment.warnings:
        lines.append("【⚠️ 风险提示】")
        for w in assessment.warnings:
            lines.append(f"  {w}")
        lines.append("")
    
    if assessment.suggestions:
        lines.append("【💡 建议】")
        for s in assessment.suggestions:
            lines.append(f"  {s}")
        lines.append("")
    
    lines.append("=" * 60)
    return "\n".join(lines)
