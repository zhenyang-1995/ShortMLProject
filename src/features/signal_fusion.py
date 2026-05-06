"""
信号融合优化模块

解决当前系统中：
1. FM与ML评分严重背离时缺乏冲突解决机制
2. 涨停加成权重过高（0.75）
3. 融合权重固定为0.5/0.5
"""

from typing import List, Dict, Optional
import numpy as np


class SignalFusion:
    """
    优化的信号融合器
    
    融合策略：
    1. 一致性加权：FM和ML方向一致时给予额外信任加分
    2. 涨停加成上限控制：防止追高风险
    3. 环境自适应权重（可选）：不同市场环境下调整FM/ML权重
    """

    # 涨停加成上限（从0.75降至0.3）
    MAX_LIMIT_UP_BONUS = 0.30

    def __init__(self, fm_weight: float = 0.5, ml_weight: float = 0.5,
                 alignment_bonus: float = 0.10,
                 use_dynamic_weight: bool = False):
        """
        Args:
            fm_weight: FM因子动量权重
            ml_weight: ML排序器权重
            alignment_bonus: 一致性额外加分
            use_dynamic_weight: 是否启用环境自适应权重
        """
        self.fm_weight = fm_weight
        self.ml_weight = ml_weight
        self.alignment_bonus = alignment_bonus
        self.use_dynamic_weight = use_dynamic_weight

    def fuse(self, fm_score: float, ml_score: float,
             limit_up_bonus: float = 0.0,
             regime: str = 'neutral') -> float:
        """
        融合FM和ML分数
        
        Args:
            fm_score: 因子动量分数（已归一化到0-1）
            ml_score: ML排序器分数（已归一化到0-1）
            limit_up_bonus: 涨停加成（原始值）
            regime: 市场状态（可选，用于动态权重）
            
        Returns:
            融合后的分数
        """
        # Step 1: 动态权重调整（如果启用）
        if self.use_dynamic_weight:
            w_fm, w_ml = self._get_dynamic_weights(regime)
        else:
            w_fm, w_ml = self.fm_weight, self.ml_weight

        # Step 2: 计算一致性
        # FM和ML的百分位排名差距越小，一致性越高
        alignment = 1.0 - abs(fm_score - ml_score)

        # Step 3: 基础融合分数
        base_score = w_fm * fm_score + w_ml * ml_score

        # Step 4: 一致性加分（方向一致时更可信）
        consistency_bonus = self.alignment_bonus * alignment

        # Step 5: 涨停加成上限控制
        capped_limit_bonus = min(limit_up_bonus, self.MAX_LIMIT_UP_BONUS)

        # Step 6: 最终分数
        final_score = base_score + consistency_bonus + capped_limit_bonus

        return min(1.0, final_score)

    def _get_dynamic_weights(self, regime: str) -> tuple:
        """
        根据市场环境调整FM/ML权重
        
        趋势市：因子动量更可靠（FM权重高）
        震荡市：ML更可靠（ML权重高）
        """
        weights = {
            'bull': (0.7, 0.3),      # 牛市：FM主导
            'bear': (0.3, 0.7),      # 熊市：ML主导
            'choppy': (0.3, 0.7),    # 震荡：ML主导
            'neutral': (0.5, 0.5),   # 中性：均衡
        }
        return weights.get(regime, (0.5, 0.5))

    def batch_fuse(self, stocks: List[Dict]) -> List[Dict]:
        """
        批量融合
        
        Args:
            stocks: [{'code': str, 'fm_score': float, 'ml_score': float,
                     'limit_up_bonus': float, 'regime': str}, ...]
            
        Returns:
            融合后的股票列表（增加 'fused_score' 字段）
        """
        # 先对fm_score和ml_score进行截面归一化（如果尚未归一化）
        if stocks:
            fm_scores = [s.get('fm_score', 0) for s in stocks]
            ml_scores = [s.get('ml_score', 0) for s in stocks]
            
            fm_min, fm_max = min(fm_scores), max(fm_scores)
            ml_min, ml_max = min(ml_scores), max(ml_scores)
            
            for s in stocks:
                fm = s.get('fm_score', 0)
                ml = s.get('ml_score', 0)
                
                # Min-Max归一化到 [0, 1]
                fm_norm = (fm - fm_min) / (fm_max - fm_min) if fm_max > fm_min else 0.5
                ml_norm = (ml - ml_min) / (ml_max - ml_min) if ml_max > ml_min else 0.5
                
                s['fused_score'] = self.fuse(
                    fm_norm, ml_norm,
                    limit_up_bonus=s.get('limit_up_bonus', 0),
                    regime=s.get('regime', 'neutral')
                )
        
        return stocks
