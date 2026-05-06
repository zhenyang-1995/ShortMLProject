"""
动态权重优化器 (Dynamic Weight Optimizer)

基于分群Grid Search寻找最优五维权重：
1. 按市场状态 × 选股模式分25组
2. 每组遍历500-800种权重组合
3. 以回测Sharpe为优化目标
4. 输出最优权重表 OPTIMAL_WEIGHTS
"""

from typing import List, Dict, Tuple
from datetime import date
from itertools import product
import numpy as np


class DynamicWeightOptimizer:
    """
    分群最优权重搜索器
    
    Usage:
        optimizer = DynamicWeightOptimizer()
        optimal_weights = optimizer.search(
            all_day_bars, signals, trading_days,
            scorer_class=FiveDimensionScorer,
            backtest_fn=simple_backtest
        )
    """

    def __init__(self):
        self.market_states = ['牛市主升', '发酵期', '修复期', '震荡市', '退潮期']
        self.modes = ['弱转强', '炸板回封', '龙头反包', '龙回头', '放量突破']

    def generate_weight_grid(self, step: int = 5) -> List[Dict[str, int]]:
        """
        生成权重搜索空间
        
        五维权重总和=100，步长默认5
        """
        grid = []
        for price_w in range(10, 41, step):
            for vol_w in range(10, 41, step):
                for struct_w in range(10, 41, step):
                    for status_w in range(10, 41, step):
                        emotion_w = 100 - price_w - vol_w - struct_w - status_w
                        if 5 <= emotion_w <= 25:
                            grid.append({
                                'price': price_w,
                                'volume': vol_w,
                                'structure': struct_w,
                                'status': status_w,
                                'emotion': emotion_w,
                            })
        return grid

    def classify_market_state(self, stats: Dict) -> str:
        """
        根据市场统计数据判断市场状态
        
        简化版（基于已有SentimentAnalyzer的输出）
        """
        limit_up = stats.get('limit_up', 0)
        limit_down = stats.get('limit_down', 0)
        up_ratio = stats.get('up_ratio', 0.5)
        broken_limit = stats.get('broken_limit_up', 0)

        if limit_up > 100 and limit_down == 0 and up_ratio > 0.70:
            return '牛市主升'
        elif limit_up > 50 and limit_down < 5 and up_ratio > 0.55:
            return '发酵期'
        elif limit_up > 30 and limit_down < 10 and up_ratio > 0.45:
            return '修复期'
        elif limit_down > 20 or broken_limit > 30:
            return '退潮期'
        else:
            return '震荡市'

    def search(self,
               all_day_bars: Dict[str, List],
               signals: List[Dict],
               trading_days: List[date],
               market_stats_by_day: Dict[date, Dict],
               scorer_class,
               backtest_fn,
               step: int = 10) -> Dict[str, Dict[str, int]]:
        """
        运行分群Grid Search
        
        Args:
            all_day_bars: 全市场日线数据
            signals: 历史信号列表
            trading_days: 交易日列表
            market_stats_by_day: 每日市场统计数据
            scorer_class: 评分器类（如 FiveDimensionScorer）
            backtest_fn: 回测函数，接收(weights, group_signals)返回sharpe
            step: 权重搜索步长（默认10，加速搜索；精细搜索用5）
            
        Returns:
            {'市场状态_模式': {'price': x, 'volume': y, ...}}
        """
        weight_grid = self.generate_weight_grid(step=step)
        print(f"Weight grid size: {len(weight_grid)} combinations")

        # 按 (market_state, mode) 分组信号
        grouped_signals = {}
        for s in signals:
            day = s.get('date')
            mode = s.get('mode', 'unknown')
            stats = market_stats_by_day.get(day, {})
            mstate = self.classify_market_state(stats)
            key = f"{mstate}_{mode}"
            if key not in grouped_signals:
                grouped_signals[key] = []
            grouped_signals[key].append(s)

        optimal_weights = {}

        for key, group_signals in grouped_signals.items():
            if len(group_signals) < 30:
                print(f"  [SKIP] {key}: only {len(group_signals)} signals, too few for optimization")
                continue

            print(f"\nOptimizing: {key} ({len(group_signals)} signals)")
            best_sharpe = -999
            best_w = None

            for w in weight_grid:
                sharpe = backtest_fn(w, group_signals, all_day_bars)
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_w = w

            if best_w:
                optimal_weights[key] = best_w
                print(f"  Best Sharpe: {best_sharpe:.3f}, Weights: {best_w}")

        return optimal_weights

    def save_weights(self, weights: Dict, filepath: str):
        """保存最优权重到配置文件"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(weights, f, ensure_ascii=False, indent=2)
        print(f"Optimal weights saved to {filepath}")

    def load_weights(self, filepath: str) -> Dict:
        """从配置文件加载最优权重"""
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
