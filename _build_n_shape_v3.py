# -*- coding: utf-8 -*-
"""
超轻量N字反包训练数据构建 (v3)

两步法：
1. 纯日线快速遍历，找出所有N字候选日期（不加载5分钟数据）
2. 只对候选加载5分钟数据，提取完整特征

限制：最近2年最活跃的200只股票
"""
import sys, gzip, pickle, json, warnings
from datetime import date
from dataclasses import dataclass
from typing import List, Optional
from collections import defaultdict
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from data.tdx_parser import Bar
from features.n_shape_features import NShapeFeatureExtractor, NShapeFeatures

COMMISSION = 0.0003
SLIPPAGE = 0.001
STAMP_TAX = 0.001
TOTAL_COST = COMMISSION * 2 + STAMP_TAX + SLIPPAGE * 2


def load_cached_bars(cache_file: Path) -> List[Bar]:
    with gzip.open(cache_file, 'rb') as f:
        return pickle.load(f)


def is_limit_up(bar, prev_close, code=''):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    thresh = 0.195 if code.startswith(('30', '68')) else 0.095
    return ret >= thresh


def find_n_shape_candidates(day_bars: List[Bar], code: str, hold_days: int = 3) -> List[dict]:
    """纯日线快速检测N字候选，返回候选列表含t_idx和基本info"""
    if len(day_bars) < 60:
        return []
    candidates = []
    start_idx = max(30, len(day_bars) - 500)
    for t_idx in range(start_idx, len(day_bars) - hold_days - 1):
        t_bar = day_bars[t_idx]
        if t_bar.close <= t_bar.open:
            continue
        # 搜索涨停日
        for li in range(t_idx - 3, max(0, t_idx - 13), -1):
            if li < 1:
                continue
            limit_bar = day_bars[li]
            if not is_limit_up(limit_bar, day_bars[li-1].close, code):
                continue
            if li + 1 > t_idx:
                continue
            break_bar = day_bars[li + 1]
            if is_limit_up(break_bar, limit_bar.close, code):
                continue
            # 回调段
            pullback_bars = day_bars[li+1:t_idx]
            if len(pullback_bars) < 2 or len(pullback_bars) > 7:
                continue
            min_low = min(b.low for b in pullback_bars)
            if min_low < limit_bar.low * 0.985:
                continue
            min_close = min(b.close for b in pullback_bars)
            depth = (min_close - limit_bar.close) / limit_bar.close
            if depth < -0.18 or depth > -0.005:
                continue
            if t_bar.close < limit_bar.high * 0.98:
                continue
            # 计算标签
            t1_bar = day_bars[t_idx + 1]
            exit_bar = day_bars[t_idx + 1 + hold_days]
            entry_price = t1_bar.open * (1 + SLIPPAGE)
            exit_price = exit_bar.close * (1 - SLIPPAGE)
            actual_return = (exit_price - entry_price) / entry_price - TOTAL_COST
            candidates.append({
                't_idx': t_idx,
                'target_date': t_bar.dt.date() if hasattr(t_bar.dt, 'date') else t_bar.dt,
                'limit_date': limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt,
                'actual_return': actual_return,
                't1_open': t1_bar.open,
                't_close': t_bar.close,
                'limit_close': limit_bar.close,
                'limit_high': limit_bar.high,
                'pullback_low': min_low,
                'pullback_depth': depth,
                'pullback_days': len(pullback_bars),
            })
            break
    return candidates


def main():
    HOLD_DAYS = 3
    PROFIT_THRESHOLD = 0.03
    cache_dir = Path('data/cache')
    
    print("=== N字反包训练数据构建 (v3 超轻量) ===")
    
    day_files = sorted(cache_dir.glob('*_day.pkl.gz'))
    print(f"发现 {len(day_files)} 个日线缓存")
    
    # 第一步：纯日线快速扫描所有股票
    print("\n[1/3] 纯日线扫描N字候选...")
    all_candidates = []
    for idx, df in enumerate(day_files):
        if idx % 1000 == 0 and idx > 0:
            print(f"  已扫描 {idx}/{len(day_files)}，找到 {len(all_candidates)} 个候选...")
        try:
            bars = load_cached_bars(df)
            if len(bars) < 60:
                continue
            recent_amount = [b.amount for b in bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 30_000_000:
                continue
            code = df.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('bj_', '')
            cands = find_n_shape_candidates(bars, code, HOLD_DAYS)
            for c in cands:
                c['code'] = code
                c['day_bars'] = bars
                c['min5_file'] = df.parent / df.name.replace('_day', '_min5')
            all_candidates.extend(cands)
        except Exception:
            pass
    
    print(f"\n  共找到 {len(all_candidates)} 个N字候选")
    
    if len(all_candidates) < 50:
        print("候选太少，无法训练")
        return
    
    # 第二步：对候选加载5分钟数据，提取完整特征
    print("\n[2/3] 提取完整特征...")
    extractor = NShapeFeatureExtractor()
    
    samples = []
    for idx, cand in enumerate(all_candidates):
        if idx % 100 == 0 and idx > 0:
            print(f"  已处理 {idx}/{len(all_candidates)}...")
        
        min5_bars = []
        if cand['min5_file'].exists():
            try:
                min5_bars = load_cached_bars(cand['min5_file'])
            except Exception:
                pass
        
        nf = extractor.extract(cand['code'], cand['day_bars'], min5_bars if min5_bars else None,
                               cand['target_date'], None)
        if nf is None:
            continue
        
        actual_return = cand['actual_return']
        samples.append({
            'code': cand['code'],
            'date': cand['target_date'],
            'features': nf.to_vector(),
            'feature_names': NShapeFeatures.feature_names(),
            'label_binary': 1 if actual_return >= PROFIT_THRESHOLD else 0,
            'label_rank': 0,
            'actual_return': actual_return,
            't1_open': cand['t1_open'],
            't_close': cand['t_close'],
            'limit_close': cand['limit_close'],
            'limit_high': cand['limit_high'],
            'pullback_low': cand['pullback_low'],
            'hold_days': HOLD_DAYS,
        })
    
    print(f"\n  共提取 {len(samples)} 个有效样本")
    
    if len(samples) < 50:
        print("样本太少")
        return
    
    # 分配rank
    print("\n[3/3] 分配标签并保存...")
    samples_by_date = defaultdict(list)
    for s in samples:
        samples_by_date[s['date']].append(s)
    
    for d, ss in samples_by_date.items():
        ss.sort(key=lambda x: x['actual_return'], reverse=True)
        n = len(ss)
        for i, s in enumerate(ss):
            s['label_rank'] = min(4, int(i / max(1, n / 5)))
    
    pos = sum(1 for s in samples if s['label_binary'] == 1)
    neg = len(samples) - pos
    pos_ret = [s['actual_return'] for s in samples if s['label_binary'] == 1]
    neg_ret = [s['actual_return'] for s in samples if s['label_binary'] == 0]
    print(f"正样本: {pos} ({pos/len(samples):.1%}), 负样本: {neg}")
    print(f"正样本平均收益: {sum(pos_ret)/len(pos_ret):.2%}, 负样本平均收益: {sum(neg_ret)/len(neg_ret):.2%}")
    
    # 保存为简单dict列表，避免dataclass序列化问题
    output_path = f'data/training/n_shape_samples_hd{HOLD_DAYS}_pt{int(PROFIT_THRESHOLD*100)}.pkl.gz'
    with gzip.open(output_path, 'wb') as f:
        pickle.dump(samples, f)
    print(f"\n样本已保存: {output_path}")
    
    # 买入价区间分析
    print("\n=== 买入价区间分析 ===")
    success = [s for s in samples if s['label_binary'] == 1]
    failure = [s for s in samples if s['label_binary'] == 0]
    
    def analyze(ss, name):
        if not ss:
            return
        ratios = [(s['t1_open'] - s['t_close']) / s['t_close'] for s in ss]
        ratios.sort()
        n = len(ratios)
        print(f"\n{name} (n={n}):")
        print(f"  开盘相对T收盘: min={ratios[0]:+.2%} max={ratios[-1]:+.2%} mean={sum(ratios)/n:+.2%} med={ratios[n//2]:+.2%}")
        for low, high in [(-0.05, -0.02), (-0.02, 0.0), (0.0, 0.02), (0.02, 0.05), (0.05, 0.10)]:
            total = len([s for s in samples if low <= (s['t1_open'] - s['t_close'])/s['t_close'] < high])
            ok = len([s for s in ss if low <= (s['t1_open'] - s['t_close'])/s['t_close'] < high])
            if total > 0:
                print(f"  区间 [{low:+.0%}, {high:+.0%}): 总数{total} 成功{ok} 率{ok/total:.1%}")
    
    analyze(success, "成功")
    analyze(failure, "失败")
    
    # 特征分组分析
    print("\n=== 特征分组成功率 ===")
    fnames = NShapeFeatures.feature_names()
    
    def group_analysis(feat_name, bins, labels):
        idx = fnames.index(feat_name)
        groups = defaultdict(list)
        for s in samples:
            val = s['features'][idx]
            for i, (lo, hi) in enumerate(bins):
                if lo <= val < hi:
                    groups[labels[i]].append(s)
                    break
        for label, group in groups.items():
            if not group:
                continue
            ok = sum(1 for s in group if s['label_binary'] == 1)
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
    group_analysis('limit_up_style', [(-2, 0), (0, 1), (1, 2), (2, 3), (3, 5)],
                   ['一字板(0)', '秒板(1)', '快速板(2)', '午后板(3)', '烂板(4+)'])
    group_analysis('trend_15m_bull', [(0, 1), (1, 2)], ['15m非多头', '15m多头'])
    group_analysis('trend_60m_bull', [(0, 1), (1, 2)], ['60m非多头', '60m多头'])


if __name__ == '__main__':
    main()
