# -*- coding: utf-8 -*-
"""
轻量版N字反包训练数据构建
- 只扫描最近2年最活跃的500只股票
- 跳过市场环境特征（设为0）
- 单进程但减少IO
"""
import sys, os, pickle, gzip, json, warnings
from datetime import date, timedelta
from dataclasses import dataclass
from typing import List, Optional, Dict
from collections import defaultdict
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from data.tdx_parser import TDXParser, Bar
from features.n_shape_features import NShapeFeatureExtractor, NShapeFeatures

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


def compute_label(day_bars, t_idx, hold_days=3):
    if t_idx + 1 + hold_days >= len(day_bars):
        return None
    t1_bar = day_bars[t_idx + 1]
    exit_bar = day_bars[t_idx + 1 + hold_days]
    entry_price = t1_bar.open * (1 + SLIPPAGE)
    exit_price = exit_bar.close * (1 - SLIPPAGE)
    gross = (exit_price - entry_price) / entry_price
    actual = gross - TOTAL_COST
    max_p = 0.0
    max_l = 0.0
    for i in range(t_idx + 1, min(t_idx + 1 + hold_days + 1, len(day_bars))):
        max_p = max(max_p, (day_bars[i].high - entry_price) / entry_price)
        max_l = min(max_l, (day_bars[i].low - entry_price) / entry_price)
    return {'actual_return': actual, 't1_open': t1_bar.open, 'max_profit': max_p, 'max_loss': max_l}


def process_stock(code, day_bars, min5_bars, hold_days, profit_threshold):
    if len(day_bars) < 60:
        return []
    extractor = NShapeFeatureExtractor()
    samples = []
    # 只扫描最近500个交易日
    start_idx = max(30, len(day_bars) - 500)
    for t_idx in range(start_idx, len(day_bars) - hold_days - 1):
        target_date = day_bars[t_idx].dt.date() if hasattr(day_bars[t_idx].dt, 'date') else day_bars[t_idx].dt
        nf = extractor.extract(code, day_bars, min5_bars, target_date, None)
        if nf is None:
            continue
        label_info = compute_label(day_bars, t_idx, hold_days)
        if label_info is None:
            continue
        actual_return = label_info['actual_return']
        samples.append(NShapeSample(
            code=code, date=target_date,
            features=nf.to_vector(), feature_names=NShapeFeatures.feature_names(),
            label_binary=1 if actual_return >= profit_threshold else 0,
            label_rank=0, actual_return=actual_return,
            t1_open=label_info['t1_open'], t_close=nf.t_close,
            limit_close=nf.limit_close, limit_high=nf.limit_high,
            pullback_low=nf.pullback_low, hold_days=hold_days,
            max_profit_pct=label_info['max_profit'], max_loss_pct=label_info['max_loss']
        ))
    return samples


def main():
    parser = TDXParser()
    HOLD_DAYS = 3
    PROFIT_THRESHOLD = 0.03
    
    print("=== N字反包训练数据构建 (轻量版) ===")
    print(f"持有期: {HOLD_DAYS}天, 成功阈值: {PROFIT_THRESHOLD:.1%}")
    
    # 收集所有股票及其最近20日平均成交额
    print("\n[1/3] 扫描股票活跃度...")
    stock_scores = []
    count = 0
    for market in ['sh', 'sz']:
        for code, mkt, filepath in parser.iter_all_stocks(market, 'day'):
            count += 1
            if count % 2000 == 0:
                print(f"  已扫描 {count} 只...")
            try:
                bars = parser.read_day_bars(code, market)
                if len(bars) < 60:
                    continue
                recent_amount = [b.amount for b in bars[-20:]]
                avg_amount = sum(recent_amount) / len(recent_amount)
                if avg_amount < 30_000_000:  # 降低到3千万
                    continue
                stock_scores.append((code, market, avg_amount, bars))
            except Exception:
                pass
    
    # 按成交额排序，取前800只
    stock_scores.sort(key=lambda x: x[2], reverse=True)
    selected = stock_scores[:800]
    print(f"  共扫描 {count} 只，选取前 {len(selected)} 只最活跃股票")
    
    # 释放内存
    stock_scores = None
    
    # 提取N字样本
    print("\n[2/3] 提取N字样本...")
    all_samples = []
    for idx, (code, market, _, day_bars) in enumerate(selected):
        if idx % 100 == 0 and idx > 0:
            print(f"  已处理 {idx}/{len(selected)} 只，找到 {len(all_samples)} 个样本...")
        
        min5_bars = []
        try:
            min5_bars = parser.read_min5_bars(code, market)
        except Exception:
            pass
        
        samples = process_stock(code, day_bars, min5_bars if min5_bars else None, HOLD_DAYS, PROFIT_THRESHOLD)
        all_samples.extend(samples)
    
    print(f"\n  共提取 {len(all_samples)} 个N字反包样本")
    
    if len(all_samples) < 50:
        print("样本太少，无法训练")
        return
    
    # 分配rank
    print("\n[3/3] 分配标签并保存...")
    samples_by_date = defaultdict(list)
    for s in all_samples:
        samples_by_date[s.date].append(s)
    
    for d, samples in samples_by_date.items():
        samples.sort(key=lambda x: x.actual_return, reverse=True)
        n = len(samples)
        for i, s in enumerate(samples):
            s.label_rank = min(4, int(i / max(1, n / 5)))
    
    pos = sum(1 for s in all_samples if s.label_binary == 1)
    neg = len(all_samples) - pos
    pos_ret = [s.actual_return for s in all_samples if s.label_binary == 1]
    neg_ret = [s.actual_return for s in all_samples if s.label_binary == 0]
    print(f"正样本: {pos} ({pos/len(all_samples):.1%}), 负样本: {neg}")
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
    
    def analyze(samples, name):
        if not samples:
            return
        ratios = [(s.t1_open - s.t_close) / s.t_close for s in samples]
        ratios.sort()
        n = len(ratios)
        print(f"\n{name} (n={n}):")
        print(f"  开盘相对T收盘: min={ratios[0]:+.2%} max={ratios[-1]:+.2%} mean={sum(ratios)/n:+.2%} med={ratios[n//2]:+.2%}")
        for low, high in [(-0.05, -0.02), (-0.02, 0.0), (0.0, 0.02), (0.02, 0.05), (0.05, 0.10)]:
            total = len([s for s in all_samples if low <= (s.t1_open - s.t_close)/s.t_close < high])
            ok = len([s for s in samples if low <= (s.t1_open - s.t_close)/s.t_close < high])
            if total > 0:
                print(f"  区间 [{low:+.0%}, {high:+.0%}): 总数{total} 成功{ok} 率{ok/total:.1%}")
    
    analyze(success, "成功")
    analyze(failure, "失败")
    
    # 特征分组分析
    print("\n=== 特征分组成功率 ===")
    
    def group_analysis(extractor, bins, labels):
        groups = defaultdict(list)
        for s in all_samples:
            # 从features向量中恢复特征值
            idx = NShapeFeatures.feature_names().index(extractor)
            val = s.features[idx]
            for i, (lo, hi) in enumerate(bins):
                if lo <= val < hi:
                    groups[labels[i]].append(s)
                    break
        for label, group in groups.items():
            if not group:
                continue
            ok = sum(1 for s in group if s.label_binary == 1)
            print(f"  {label}: n={len(group)} ok={ok} rate={ok/len(group):.1%}")
    
    group_analysis('pullback_depth', [(-0.20, -0.10), (-0.10, -0.06), (-0.06, -0.03), (-0.03, 0.0)],
                   ['深度回调(10-20%)', '中度回调(6-10%)', '浅度回调(3-6%)', '微回调(0-3%)'])
    group_analysis('rebound_ret', [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 1.0)],
                   ['弱反包(0-2%)', '中反包(2-5%)', '强反包(5-10%)', '超强反包(10%+)'])
    group_analysis('rebound_vol_vs_limit', [(0.0, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 5.0)],
                   ['缩量反包(<0.8x)', '平量反包(0.8-1.0x)', '放量反包(1.0-1.3x)', '巨量反包(1.3x+)'])
    group_analysis('alignment_score', [(0, 1), (1, 2), (2, 3), (3, 4)],
                   ['无共振(0)', '弱共振(1)', '中共振(2)', '强共振(3)'])
    group_analysis('pullback_vol_shrink', [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)],
                   ['缩量少(<30%)', '缩量一般(30-50%)', '缩量明显(50-70%)', '极度缩量(70%+)'])
    group_analysis('break_day_ret', [(-0.10, -0.03), (-0.03, 0.0), (0.0, 0.03), (0.03, 0.10)],
                   ['断板大跌(3-10%)', '断板微跌(0-3%)', '断板小涨(0-3%)', '断板大涨(3%+)'])


if __name__ == '__main__':
    main()
