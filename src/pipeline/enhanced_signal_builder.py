"""
Enhanced Signal Builder
集成 Phase 3/4/5 新模块到统一的每日信号生成器

Usage:
    from pipeline.enhanced_signal_builder import EnhancedSignalBuilder
    builder = EnhancedSignalBuilder(optimal_weights={'price':30,'volume':15,'structure':30,'status':15,'emotion':10})
    signals, meta = builder.build_signals(target_date, all_day_bars, all_min5_bars)
"""

from datetime import date, timedelta
from typing import List, Dict, Optional, Tuple
from statistics import mean
import numpy as np

from features.candidate_pool import CandidatePoolBuilder
from features.dragon_tier import DragonTierClassifier
from features.shi_score import ShiScoreCalculator
from features.five_dim_scorer import FiveDimensionScorer
from features.power_features import PowerFeatureExtractor
from features.signal_fusion import SignalFusion
from features.early_leader_detector import EarlyLeaderDetector
from backtest.engine import Signal


class EnhancedSignalBuilder:
    """
    增强版信号生成器
    
    集成模块:
    - shi_score: "势"的量化，<30空仓
    - five_dim_scorer: 五维动态评分替代15分制
    - dragon_tier: 龙头等级定级(T1-T4)
    - power_features: 力量型特征(抗跌/一致/气势)
    - signal_fusion: FM/ML信号融合优化
    """

    def __init__(self,
                 optimal_weights: Optional[Dict[str, float]] = None,
                 five_dim_threshold: float = 30.0,
                 max_signals_per_day: int = 5,
                 use_power_features: bool = True,
                 use_fusion: bool = True,
                 use_early_leader: bool = False,
                 ml_mode: str = 'bonus'):  # 'bonus' | 'bonus_aggressive' | 'veto'
        """
        Args:
            optimal_weights: 五维最优权重，None则用默认
            five_dim_threshold: 五维评分门槛，低于此值淘汰
            max_signals_per_day: 每日最大信号数
            use_power_features: 是否使用力量型特征加成
            use_fusion: 是否使用信号融合
        """
        self.shi_calc = ShiScoreCalculator()
        self.dragon_tier = DragonTierClassifier()
        self.five_dim = FiveDimensionScorer(optimal_weights)
        self.power_extractor = PowerFeatureExtractor()
        self.signal_fusion = SignalFusion()
        self.pool_builder = CandidatePoolBuilder()

        self.five_dim_threshold = five_dim_threshold
        self.max_signals_per_day = max_signals_per_day
        self.use_power_features = use_power_features
        self.use_fusion = use_fusion
        self.use_early_leader = use_early_leader
        self.ml_mode = ml_mode
        self.early_detector = EarlyLeaderDetector()

        # 缓存全市场截面指标，避免重复计算
        self._tier_cache: Dict[date, Dict[str, object]] = {}

    def build_signals(self,
                      target_date: date,
                      all_day_bars: Dict[str, List],
                      all_min5_bars: Optional[Dict[str, List]] = None,
                      ml_scores: Optional[Dict[str, float]] = None,
                      market_regime: str = 'neutral',
                      market_stats: Optional[Dict] = None,
                      use_early_leader: bool = False) -> Tuple[List[Signal], Dict]:
        """
        生成某交易日的增强信号

        Args:
            target_date: 目标日期(T日)
            all_day_bars: {code: [Bar]} 全市场日线数据(已截断到target_date)
            all_min5_bars: {code: [Bar]} 全市场5分钟数据
            ml_scores: {code: float} ML模型预测分数(可选)
            market_regime: 市场状态 'bull'/'bear'/'neutral'
            market_stats: 市场统计数据(来自SentimentAnalyzer.calc_daily_stats)

        Returns:
            (signals_list, metadata_dict)
        """
        meta = {'date': target_date, 'steps': []}

        # Step 1: "势"判断(基于全市场情绪，快速空仓决策)
        # 注意：此判断在backtest中已由SentimentAnalyzer处理，这里保留为二次保险
        if market_stats:
            up_ratio = market_stats.get('up_ratio', 0.5)
            limit_up = market_stats.get('limit_up_count', 0)
            limit_down = market_stats.get('limit_down_count', 0)
            prev_limit_perf = market_stats.get('prev_limit_up_perf', 0)
            # 极端情况才空仓：上涨占比<20% 且 跌停数>0，或 跌停>涨停且前日涨停亏损
            if (up_ratio < 0.20 and limit_down > 0) or (limit_down > limit_up and prev_limit_perf < -0.02):
                meta['steps'].append(f"极端弱势(up_ratio={up_ratio:.1%})，战略空仓")
                return [], meta
        meta['steps'].append("大势判断通过")

        # Step 2: 计算截面排名数据(用于五维status评分和龙头定级)
        metrics = []
        valid_codes = []
        for code, bars in all_day_bars.items():
            if len(bars) < 20:
                continue
            m = self.dragon_tier._calc_metrics(code, bars, target_date)
            if m:
                metrics.append(m)
                valid_codes.append(code)
        
        cross_section = {}
        if metrics:
            ranked = self.dragon_tier._rank_cross_section(metrics)
            for m in ranked:
                cross_section[m['code']] = {
                    'change_rank_pct': m.get('change_rank_pct', 0.5),
                    'amount_rank_pct': m.get('amount_rank_pct', 0.5),
                    'ret5_rank_pct': m.get('ret5_rank_pct', 0.5),
                }
        
        # Step 3: 五维评分过滤弱势股
        passed_codes = []
        five_dim_scores = {}
        for code in valid_codes:
            bars = all_day_bars[code]
            result = self.five_dim.score(code, bars, target_date,
                                         market_stats=market_stats,
                                         cross_section=cross_section)
            score = result['total']
            five_dim_scores[code] = score
            if score >= self.five_dim_threshold:
                passed_codes.append(code)

        meta['steps'].append(f"五维评分过滤: {len(valid_codes)} -> {len(passed_codes)} 只 (门槛={self.five_dim_threshold})")

        # Step 4: 龙头等级定级(缓存)
        if target_date not in self._tier_cache:
            self._tier_cache[target_date] = self.dragon_tier.classify_all(
                {c: all_day_bars[c] for c in passed_codes if c in all_day_bars},
                target_date
            )
        tier_results = self._tier_cache[target_date]

        # Step 4: 候选池生成（右侧模式 或 左侧启动期）
        candidates = []
        
        if use_early_leader or self.use_early_leader:
            # ========== 左侧启动期识别（选项B）==========
            early_results = self.early_detector.scan_market(
                {c: all_day_bars[c] for c in passed_codes if c in all_day_bars},
                target_date
            )
            
            for er in early_results:
                code = er.code
                bars = all_day_bars[code]
                five_score = five_dim_scores.get(code, 0.0)
                
                # 龙头等级（用于仓位管理）
                tier_res = tier_results.get(code)
                tier = tier_res.tier if tier_res else 'T4'
                
                # 启动期股票默认给中等仓位，不追T1/T2重仓
                # 用 early score 作为基础分
                final_score = er.score
                
                # 五维评分加成
                final_score += five_score * 0.3
                
                # 力量型特征
                power_bonus = 0.0
                if self.use_power_features:
                    power = self.power_extractor.extract(code, bars)
                    power_bonus = (
                        power.get('consistency', 0) * 0.05 +
                        power.get('momentum_quality', 0) * 0.03
                    )
                final_score += power_bonus
                
                # 找到今日Bar
                today_bar = None
                for b in bars:
                    d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                    if d == target_date:
                        today_bar = b
                        break
                if today_bar is None:
                    continue
                
                atr = self._estimate_atr(bars)
                candidates.append({
                    'code': code,
                    'score': final_score,
                    'fm_score': er.score,
                    'five_score': five_score,
                    'ml_score': 0.0,
                    'tier': tier,
                    'tier_score': tier_res.score if tier_res else 0,
                    'power': power if self.use_power_features else {},
                    'today_bar': today_bar,
                    'atr': atr,
                    'mode': 'early_leader',
                })
            
            meta['steps'].append(f"启动期识别: {len(candidates)} 只")
        else:
            # ========== 右侧模式识别（选项A，原逻辑+修正仓位）==========
            for code in passed_codes:
                bars = all_day_bars[code]
                min5 = all_min5_bars.get(code) if all_min5_bars else None

                pool_cands = self.pool_builder.build_pool(code, bars, target_date=target_date, min5_bars=min5)
                if not pool_cands:
                    continue

                best_pool = max(pool_cands, key=lambda c: c.score)
                fm_score = best_pool.score
                five_score = five_dim_scores.get(code, 0.0)

                tier_res = tier_results.get(code)
                tier = tier_res.tier if tier_res else 'T4'

                power_bonus = 0.0
                if self.use_power_features:
                    power = self.power_extractor.extract(code, bars)
                    power_bonus = (
                        power.get('consistency', 0) * 0.05 +
                        power.get('momentum_quality', 0) * 0.03 +
                        power.get('resilience', 0) * 0.02
                    )

                if self.use_fusion:
                    final_score = self.signal_fusion.fuse(five_score, fm_score, regime=market_regime)
                else:
                    final_score = five_score * 0.6 + fm_score * 0.4

                # FIX P0: 先收集原始ml_score，不做>0门槛过滤，也不直接融合
                # 截面归一化和融合在 _fuse_ml_scores() 中统一处理
                ml_score = ml_scores.get(code, 0.0) if ml_scores else 0.0

                tier_bonus_map = {'T1': 8.0, 'T2': 4.0, 'T3': 1.5, 'T4': 0.0}
                final_score += tier_bonus_map.get(tier, 0.0)
                final_score += power_bonus

                today_bar = None
                for b in bars:
                    d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                    if d == target_date:
                        today_bar = b
                        break
                if today_bar is None:
                    continue

                atr = self._estimate_atr(bars)
                candidates.append({
                    'code': code,
                    'score': final_score,
                    'fm_score': fm_score,
                    'five_score': five_score,
                    'ml_score': ml_score,
                    'tier': tier,
                    'tier_score': tier_res.score if tier_res else 0,
                    'power': power if self.use_power_features else {},
                    'today_bar': today_bar,
                    'atr': atr,
                    'mode': best_pool.mode,
                })

            meta['steps'].append(f"候选池: {len(candidates)} 只")

        if not candidates:
            return [], meta

        # FIX P0-BUG-3: 对ML分数做每日截面归一化，再融合到final_score
        # 必须在所有candidates收集完成后做，保证截面可比性
        candidates = self._fuse_ml_scores(candidates)

        # Step 5: 排序取Top N
        candidates.sort(key=lambda x: x['score'], reverse=True)
        top_candidates = candidates[:self.max_signals_per_day]

        # Step 6: 构建Signal对象
        signals = []
        # 获取下一个交易日(简化: 直接用target_date+1，实际应用trading_days列表)
        buy_date = target_date + timedelta(days=1)

        for c in top_candidates:
            # 按龙头等级动态调整止损/止盈/仓位
            # 修正版：T1/T2轻仓+紧止损（避免追高死扛）
            tier = c['tier']
            # T3/T4直接跳过不交易
            if tier in ('T3', 'T4'):
                continue
            
            # 创业板额外降仓（高波动）
            is_cy = c['code'].startswith('30')
            cy_factor = 0.7 if is_cy else 1.0
            
            tier_config = {
                'T1': {'pos': 0.6, 'sl_mult': 1.0, 'tp_mult': 3.0},
                'T2': {'pos': 0.4, 'sl_mult': 1.0, 'tp_mult': 2.5},
            }.get(tier, {'pos': 0.3, 'sl_mult': 1.0, 'tp_mult': 2.0})
            
            pos_mult = tier_config['pos'] * cy_factor
            sl = max(-0.03, -tier_config['sl_mult'] * c['atr'])
            tp = min(0.10, tier_config['tp_mult'] * c['atr'])
            
            signal = Signal(
                code=c['code'],
                date=target_date,
                buy_date=buy_date,
                score=round(c['score'], 2),
                buy_zone=(-0.01, 0.04),
                stop_loss=sl,
                take_profit=tp,
                hold_time=48 * 2,
                confidence=min(0.95, 0.5 + c['score'] / 200),
                atr_pct=c['atr'],
                mode=c['mode'],
                dragon_tier=tier,
            )
            # 通过修改 signal.score 来间接影响仓位（BacktestEngine用score计算Kelly）
            # 更直接的方式：把 pos_mult 存入 signal 的自定义属性
            signal._pos_multiplier = pos_mult
            signals.append(signal)

        meta['steps'].append(f"最终信号: {len(signals)} 只")
        meta['top_candidates'] = [
            {'code': c['code'], 'tier': c['tier'], 'score': round(c['score'], 2),
             'five': round(c['five_score'], 1), 'fm': round(c['fm_score'], 1),
             'ml': round(c['ml_score'], 2) if c['ml_score'] else None}
            for c in top_candidates
        ]

        return signals, meta

    def _fuse_ml_scores(self, candidates: List[Dict]) -> List[Dict]:
        """
        FIX P0-BUG-3: 对ML分数做每日截面归一化，再融合到final_score中。
        
        支持三种模式:
        - 'bonus': 保守加分 (ML_BONUS_MAX=3.0)
        - 'bonus_aggressive': 激进加分 (ML_BONUS_MAX=10.0)
        - 'veto': 否决模式，低于中位数的股票直接排除
        """
        if not candidates:
            return candidates
        
        # 收集有ML分数的candidate索引和原始值
        ml_entries = [(i, c['ml_score']) for i, c in enumerate(candidates) if c.get('ml_score', 0) != 0]
        
        if not ml_entries:
            return candidates
        
        raw_scores = [v for _, v in ml_entries]
        ml_min = min(raw_scores)
        ml_max = max(raw_scores)
        
        if self.ml_mode == 'veto':
            # 选项B: 否决模式——低于中位数的股票排除
            median_score = sorted(raw_scores)[len(raw_scores) // 2]
            filtered = []
            for idx, raw in ml_entries:
                if raw >= median_score:
                    # 保留，并做归一化标记
                    if ml_max > ml_min:
                        norm = (raw - ml_min) / (ml_max - ml_min)
                    else:
                        norm = 0.5
                    candidates[idx]['ml_score_norm'] = round(norm, 4)
                    candidates[idx]['ml_bonus'] = 0.0
                    filtered.append(candidates[idx])
            return filtered
        
        # 选项A: 加分模式
        if self.ml_mode == 'bonus_aggressive':
            ML_BONUS_MAX = 10.0  # 激进：与T1 bonus(8.0)同量级
        else:
            ML_BONUS_MAX = 3.0   # 保守（默认）
        
        for idx, raw in ml_entries:
            if ml_max > ml_min:
                norm = (raw - ml_min) / (ml_max - ml_min)
            else:
                norm = 0.5
            ml_bonus = norm * ML_BONUS_MAX
            candidates[idx]['ml_score_norm'] = round(norm, 4)
            candidates[idx]['ml_bonus'] = round(ml_bonus, 2)
            candidates[idx]['score'] += ml_bonus
        
        return candidates

    def _estimate_atr(self, bars: List, window: int = 20) -> float:
        """估算ATR百分比"""
        if len(bars) < window + 1:
            window = len(bars) - 1
        if window < 1:
            return 0.02

        trs = []
        for i in range(-window, 0):
            if i == -len(bars):
                break
            b = bars[i]
            prev = bars[i - 1]
            tr = max(
                b.high - b.low,
                abs(b.high - prev.close),
                abs(b.low - prev.close)
            )
            trs.append(tr / prev.close if prev.close > 0 else 0)

        return mean(trs) if trs else 0.02

    def clear_cache(self):
        """清除缓存（用于跨回测窗口）"""
        self._tier_cache.clear()
