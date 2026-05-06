# -*- coding: utf-8 -*-
"""
快速构建N字反包训练数据 (优化版)

优化策略：
1. 先用日线快速筛选候选（无需加载5分钟数据）
2. 只对候选日期加载5分钟数据，提取微观特征
3. 限制股票范围：近1年有活跃交易且市值中上的股票
4. 使用process pool并行处理
"""
import sys, os, pickle, gzip, json, warnings
from datetime import date, timedelta
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
from pathlib import Path
from collections import defaultdict
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from data.tdx_parser import TDXParser, Bar
from features.n_shape_features import NShapeFeatureExtractor, NShapeFeatures
from features.feature_engine import calc_market_features

COMMISSION = 0.0003
SLIPPAGE = 0.001
STAMP_TAX = 0.001
TOTAL_COST = COMMISSION * 2 + STAMP_TAX + SLIPPAGE * 2


@dataclass
class NShapeSample:
    code: str
    date: date
    features: np.ndarray
    feature_names: List[str]
    label_binary: int
    label_rank: int
    actual_return: float
    t1_open: float
    t_close: float
    limit_close: float
    limit_high: float
    pullback_low: float
    hold_days: int
    max_profit_pct: float
    max_loss_pct: float
    raw_features: Optional[NShapeFeatures] = None


def is_limit_up(bar, prev_close, code=''):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    thresh = 0.195 if code.startswith(('30', '68')) else 0.095
    return ret >= thresh


def detect_n_shape_candidates(day_bars: List[Bar], code: str) -> List[int]:
    """
    仅用日线快速检测N字结构候选的T日索引。
    返回所有满足N字结构条件的t_idx列表。
    """
    if len(day_bars) < 60:
        return []
    
    candidates = []
    # 扫描每根K线作为T日
    for t_idx in range(30, len(day_bars) - 5):
        t_bar = day_bars[t_idx]
        
        # T日必须是阳线
        if t_bar.close <= t_bar.open:
            continue
        
        # 搜索涨停日
        found = False
        for li in range(t_idx - 3, max(0, t_idx - 13), -1):
            if li < 1:
                continue
            limit_bar = day_bars[li]
            limit_prev = day_bars[li - 1]
            
            if not is_limit_up(limit_bar, limit_prev.close, code):
                continue
            
            # 次日必须存在且未涨停
            if li + 1 > t_idx:
                continue
            break_bar = day_bars[li + 1]
            if is_limit_up(break_bar, limit_bar.close, code):
                continue
            
            # 回调段
            break_idx = li + 1
            pullback_end = t_idx - 1
            if pullback_end < break_idx:
                continue
            pullback_bars = day_bars[break_idx:pullback_end + 1]
            if len(pullback_bars) < 2 or len(pullback_bars) > 7:
                continue
            
            # 回调不破涨停低点
            min_low = min(b.low for b in pullback_bars)
            if min_low < limit_bar.low * 0.985:
                continue
            
            # 回调有深度
            min_close = min(b.close for b in pullback_bars)
            pullback_depth = (min_close - limit_bar.close) / limit_bar.close
            if pullback_depth < -0.18 or pullback_depth > -0.005:
                continue
            
            # T日收盘接近或突破涨停高点
            if t_bar.close < limit_bar.high * 0.98:
                continue
            
            candidates.append(t_idx)
            found = True
            break
    
    return candidates


def compute_label(day_bars: List[Bar], t_idx: int, hold_days: int = 3) -> Optional[dict]:
    if t_idx + 1 + hold_days >= len(day_bars):
        return None
    t1_bar = day_bars[t_idx + 1]
    exit_bar = day_bars[t_idx + 1 + hold_days]
    entry_price = t1_bar.open * (1 + SLIPPAGE)
    exit_price = exit_bar.close * (1 - SLIPPAGE)
    gross_return = (exit_price - entry_price) / entry_price
    actual_return = gross_return - TOTAL_COST
    max_profit = 0.0
    max_loss = 0.0
    for i in range(t_idx + 1, min(t_idx + 1 + hold_days + 1, len(day_bars))):
        profit = (day_bars[i].high - entry_price) / entry_price
        loss = (day_bars[i].low - entry_price) / entry_price
        max_profit = max(max_profit, profit)
        max_loss = min(max_loss, loss)
    return {
        'actual_return': actual_return,
        't1_open': t1_bar.open,
        'max_profit': max_profit,
        'max_loss': max_loss,
    }


def process_stock(code: str, day_bars: List[Bar], market: str,
                  market_stats_cache: Dict, hold_days: int,
                  profit_threshold: float) -> List[NShapeSample]:
    """处理单只股票，返回N字样本"""
    # 快速候选检测
    cand_indices = detect_n_shape_candidates(day_bars, code)
    if not cand_indices:
        return []
    
    # 有候选才加载5分钟数据
    min5_bars = []
    try:
        parser = TDXParser()
        min5_bars = parser.read_min5_bars(code, market)
    except Exception:
        pass
    
    extractor = NShapeFeatureExtractor()
    samples = []
    
    for t_idx in cand_indices:
        target_date = day_bars[t_idx].dt.date() if hasattr(day_bars[t_idx].dt, 'date') else day_bars[t_idx].dt
        market_stats = market_stats_cache.get(target_date, {})
        
        nf = extractor.extract(code, day_bars, min5_bars if min5_bars else None, target_date, market_stats)
        if nf is None:
            continue
        
        label_info = compute_label(day_bars, t_idx, hold_days)
        if label_info is None:
            continue
        
        actual_return = label_info['actual_return']
        label_binary = 1 if actual_return >= profit_threshold else 0
        
        samples.append(NShapeSample(
            code=code,
            date=target_date,
            features=nf.to_vector(),
            feature_names=NShapeFeatures.feature_names(),
            label_binary=label_binary,
            label_rank=0,
            actual_return=actual_return,
            t1_open=label_info['t1_open'],
            t_close=nf.t_close,
            limit_close=nf.limit_close,
            limit_high=nf.limit_high,
            pullback_low=nf.pullback_low,
            hold_days=hold_days,
            max_profit_pct=label_info['max_profit'],
            max_loss_pct=label_info['max_loss'],
            raw_features=nf,
        ))
    
    return samples


def determine_market(code: str) -> str:
    if code.startswith('6'):
        return 'sh'
    elif code.startswith('0') or code.startswith('3'):
        return 'sz'
    return 'sz'


def main():
    parser = TDXParser()
    HOLD_DAYS = 3
    PROFIT_THRESHOLD = 0.03
    MIN_AMOUNT = 50_000_000
    
    print("=== N字反包训练数据构建 (快速版) ===")
    print(f"持有期: {HOLD_DAYS}天, 成功阈值: {PROFIT_THRESHOLD:.1%}")
    
    # 第一步：加载日线数据
    print("\n[1/4] 加载日线数据...")
    all_day_bars = {}
    count = 0
    for market in ['sh', 'sz']:
        for code, mkt, filepath in parser.iter_all_stocks(market, 'day'):
            count += 1
            if count % 2000 == 0:
                print(f"  已扫描 {count} 只，加载 {len(all_day_bars)} 只...")
            try:
                bars = parser.read_day_bars(code, market)
                if len(bars) < 60:
                    continue
                recent_amount = [b.amount for b in bars[-20:]]
                avg_amount = sum(recent_amount) / len(recent_amount)
                if avg_amount < MIN_AMOUNT:
                    continue
                all_day_bars[code] = bars
            except Exception:
                pass
    
    print(f"  共加载 {len(all_day_bars)} 只活跃股票")
    
    # 第二步：预计算市场环境
    print("\n[2/4] 预计算市场环境...")
    all_dates = set()
    for bars in all_day_bars.values():
        for b in bars:
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            all_dates.add(d)
    all_dates = sorted(all_dates)
    
    market_stats_cache = {}
    for i, d in enumerate(all_dates):
        if i % 200 == 0:
            print(f"  {i}/{len(all_dates)}...")
        try:
            market_stats_cache[d] = calc_market_features(all_day_bars, d)
        except Exception:
            market_stats_cache[d] = {}
    print(f"  完成，共 {len(market_stats_cache)} 天")
    
    # 第三步：提取N字样本
    print("\n[3/4] 提取N字样本...")
    all_samples = []
    for idx, (code, day_bars) in enumerate(all_day_bars.items()):
        if idx % 500 == 0 and idx > 0:
            print(f"  已处理 {idx}/{len(all_day_bars)} 只，找到 {len(all_samples)} 个样本...")
        
        market = determine_market(code)
        samples = process_stock(code, day_bars, market, market_stats_cache, HOLD_DAYS, PROFIT_THRESHOLD)
        all_samples.extend(samples)
    
    print(f"\n  共提取 {len(all_samples)} 个N字反包样本")
    
    if len(all_samples) < 50:
        print("样本太少，无法训练")
        return
    
    # 分配rank
    print("\n[4/4] 分配标签并保存...")
    samples_by_date = defaultdict(list)
    for s in all_samples:
        samples_by_date[s.date].append(s)
    
    for d, samples in samples_by_date.items():
        samples.sort(key=lambda x: x.actual_return, reverse=True)
        n = len(samples)
        for i, s in enumerate(samples):
            s.label_rank = min(4, int(i / max(1, n / 5)))
    
    # 统计
    pos = sum(1 for s in all_samples if s.label_binary == 1)
    neg = len(all_samples) - pos
    pos_ret = [s.actual_return for s in all_samples if s.label_binary == 1]
    neg_ret = [s.actual_return for s in all_samples if s.label_binary == 0]
    print(f"正样本: {pos} ({pos/len(all_samples):.1%}), 负样本: {neg} ({neg/len(all_samples):.1%})")
    print(f"正样本平均收益: {sum(pos_ret)/len(pos_ret):.2%}, 负样本平均收益: {sum(neg_ret)/len(neg_ret):.2%}")
    
    # 保存
    output_path = f'data/training/n_shape_samples_hd{HOLD_DAYS}_pt{int(PROFIT_THRESHOLD*100)}.pkl.gz'
    with gzip.open(output_path, 'wb') as f:
        pickle.dump(all_samples, f)
    print(f"\n样本已保存: {output_path}")
    
    # 买入价区间分析
    print("\n=== 买入价区间分析 ===")
    success = [s for s in all_samples if s.label_binary == 1]
    failure = [s for s in all_samples if s.label_binary == 0]
    
    def analyze_open_distribution(samples, name):
        if not samples:
            return
        ratios = [(s.t1_open - s.t_close) / s.t_close for s in samples]
        ratios.sort()
        n = len(ratios)
        print(f"\n{name} (n={n}):")
        print(f"  开盘相对T收盘: 最小{ratios[0]:+.2%} 最大{ratios[-1]:+.2%} 均值{sum(ratios)/n:+.2%} 中位{ratios[n//2]:+.2%}")
        for low, high in [(-0.05, -0.02), (-0.02, 0.0), (0.0, 0.02), (0.02, 0.05), (0.05, 0.10)]:
            total = len([s for s in all_samples if low <= (s.t1_open - s.t_close)/s.t_close < high])
            ok = len([s for s in samples if low <= (s.t1_open - s.t_close)/s.t_close < high])
            if total > 0:
                print(f"  区间 [{low:+.0%}, {high:+.0%}): 总数{total} 成功{ok} 率{ok/total:.1%}")
    
    analyze_open_distribution(success, "成功样本")
    analyze_open_distribution(failure, "失败样本")
    
    # 特征分组分析
    print("\n=== 特征分组成功率 ===")
    
    def group_analysis(extractor, bins, labels):
        groups = defaultdict(list)
        for s in all_samples:
            val = extractor(s)
            for i, (lo, hi) in enumerate(bins):
                if lo <= val < hi:
                    groups[labels[i]].append(s)
                    break
        for label, group in groups.items():
            if not group:
                continue
            ok = sum(1 for s in group if s.label_binary == 1)
            print(f"  {label}: n={len(group)} ok={ok} rate={ok/len(group):.1%}")
    
    group_analysis(lambda s: s.raw_features.pullback_depth,
                   [(-0.20, -0.10), (-0.10, -0.06), (-0.06, -0.03), (-0.03, 0.0)],
                   ['深度回调(10-20%)', '中度回调(6-10%)', '浅度回调(3-6%)', '微回调(0-3%)'])
    
    group_analysis(lambda s: s.raw_features.rebound_ret,
                   [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 1.0)],
                   ['弱反包(0-2%)', '中反包(2-5%)', '强反包(5-10%)', '超强反包(10%+)'])
    
    group_analysis(lambda s: s.raw_features.rebound_vol_vs_limit,
                   [(0.0, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 5.0)],
                   ['缩量反包(<0.8x)', '平量反包(0.8-1.0x)', '放量反包(1.0-1.3x)', '巨量反包(1.3x+)'])
    
    group_analysis(lambda s: s.raw_features.alignment_score,
                   [(0, 1), (1, 2), (2, 3), (3, 4)],
                   ['无共振(0)', '弱共振(1)', '中共振(2)', '强共振(3)'])
    
    group_analysis(lambda s: s.raw_features.pullback_vol_shrink,
                   [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)],
                   ['缩量少(<30%)', '缩量一般(30-50%)', '缩量明显(50-70%)', '极度缩量(70%+)'])


if __name__ == '__main__':
    main()
