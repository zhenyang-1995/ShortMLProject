# -*- coding: utf-8 -*-
"""
只处理50只最活跃个股，快速构建N字反包样本
"""
import sys, gzip, pickle, json, warnings
from datetime import date
from collections import defaultdict
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from features.n_shape_features import NShapeFeatureExtractor, NShapeFeatures

COMMISSION = 0.0003
SLIPPAGE = 0.001
STAMP_TAX = 0.001
TOTAL_COST = COMMISSION * 2 + STAMP_TAX + SLIPPAGE * 2


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def is_limit_up(bar, prev_close, code=''):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    return ret >= (0.195 if code.startswith(('30', '68')) else 0.095)


def is_stock_code(code):
    """判断是否为个股（排除指数、ETF等）"""
    if code.startswith(('880', '399', '000001', '000002', '000003', '000008', '000009', '000010')):
        return False
    if code.startswith(('sh', 'sz', 'bj')):
        c = code[3:]
        return is_stock_code(c)
    # 6/0/3/68/8开头的是个股
    return code[0] in '6038'


def main():
    HOLD_DAYS = 3
    PROFIT_THRESHOLD = 0.03
    cache_dir = Path('data/cache')
    
    print("=== N字反包样本构建 (50只最活跃个股) ===")
    
    # 过滤出个股，再按文件大小排序取前50
    all_files = [p for p in cache_dir.glob('*_day.pkl.gz') if is_stock_code(p.stem)]
    day_files = sorted(all_files, key=lambda p: p.stat().st_size, reverse=True)[:50]
    print(f"发现 {len(all_files)} 只个股缓存，选取前 {len(day_files)} 只")
    
    extractor = NShapeFeatureExtractor()
    all_samples = []
    
    for idx, df in enumerate(day_files):
        code = df.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('bj_', '')
        print(f"\n[{idx+1}/{len(day_files)}] {code}")
        
        day_bars = load_bars(df)
        print(f"  日线: {len(day_bars)} 根")
        
        min5_file = df.parent / df.name.replace('_day', '_min5')
        min5_bars = []
        if min5_file.exists():
            try:
                min5_bars = load_bars(min5_file)
                print(f"  5分钟: {len(min5_bars)} 根")
            except Exception as e:
                print(f"  5分钟加载失败: {e}")
        
        stock_samples = []
        start_idx = max(30, len(day_bars) - 300)
        for t_idx in range(start_idx, len(day_bars) - HOLD_DAYS - 1):
            target_date = day_bars[t_idx].dt.date() if hasattr(day_bars[t_idx].dt, 'date') else day_bars[t_idx].dt
            
            nf = extractor.extract(code, day_bars, min5_bars if min5_bars else None, target_date, None)
            if nf is None:
                continue
            
            if t_idx + 1 + HOLD_DAYS >= len(day_bars):
                continue
            t1_bar = day_bars[t_idx + 1]
            exit_bar = day_bars[t_idx + 1 + HOLD_DAYS]
            entry_price = t1_bar.open * (1 + SLIPPAGE)
            exit_price = exit_bar.close * (1 - SLIPPAGE)
            actual_return = (exit_price - entry_price) / entry_price - TOTAL_COST
            
            stock_samples.append({
                'code': code,
                'date': str(target_date),
                'features': nf.to_vector().tolist(),
                'feature_names': NShapeFeatures.feature_names(),
                'label_binary': 1 if actual_return >= PROFIT_THRESHOLD else 0,
                'actual_return': actual_return,
                't1_open': t1_bar.open,
                't_close': nf.t_close,
                'limit_close': nf.limit_close,
                'limit_high': nf.limit_high,
                'pullback_low': nf.pullback_low,
            })
        
        print(f"  找到 {len(stock_samples)} 个N字样本")
        all_samples.extend(stock_samples)
    
    print(f"\n总计: {len(all_samples)} 个样本")
    if len(all_samples) < 20:
        print("样本太少")
        return
    
    # 分配rank
    samples_by_date = defaultdict(list)
    for s in all_samples:
        samples_by_date[s['date']].append(s)
    
    for d, ss in samples_by_date.items():
        ss.sort(key=lambda x: x['actual_return'], reverse=True)
        n = len(ss)
        for i, s in enumerate(ss):
            s['label_rank'] = min(4, int(i / max(1, n / 5)))
    
    pos = sum(1 for s in all_samples if s['label_binary'] == 1)
    neg = len(all_samples) - pos
    pos_ret = [s['actual_return'] for s in all_samples if s['label_binary'] == 1]
    neg_ret = [s['actual_return'] for s in all_samples if s['label_binary'] == 0]
    print(f"\n正样本: {pos} ({pos/len(all_samples):.1%}), 负样本: {neg}")
    print(f"正样本平均收益: {sum(pos_ret)/len(pos_ret):.2%}, 负样本平均收益: {sum(neg_ret)/len(neg_ret):.2%}")
    
    # 保存
    output_path = f'data/training/n_shape_samples_hd{HOLD_DAYS}_pt{int(PROFIT_THRESHOLD*100)}.pkl.gz'
    with gzip.open(output_path, 'wb') as f:
        pickle.dump(all_samples, f)
    print(f"\n已保存: {output_path}")
    
    # 买入价区间
    print("\n=== 买入价区间分析 ===")
    success = [s for s in all_samples if s['label_binary'] == 1]
    failure = [s for s in all_samples if s['label_binary'] == 0]
    
    for name, ss in [('成功', success), ('失败', failure)]:
        if not ss:
            continue
        ratios = [(s['t1_open'] - s['t_close']) / s['t_close'] for s in ss]
        ratios.sort()
        n = len(ratios)
        print(f"\n{name} (n={n}):")
        print(f"  min={ratios[0]:+.2%} max={ratios[-1]:+.2%} mean={sum(ratios)/n:+.2%} med={ratios[n//2]:+.2%}")
        for low, high in [(-0.05, -0.02), (-0.02, 0.0), (0.0, 0.02), (0.02, 0.05), (0.05, 0.10)]:
            total = len([s for s in all_samples if low <= (s['t1_open'] - s['t_close'])/s['t_close'] < high])
            ok = len([s for s in ss if low <= (s['t1_open'] - s['t_close'])/s['t_close'] < high])
            if total > 0:
                print(f"  [{low:+.0%}, {high:+.0%}): 总数{total} 成功{ok} 率{ok/total:.1%}")
    
    # 特征分组
    print("\n=== 特征分组成功率 ===")
    fnames = NShapeFeatures.feature_names()
    
    def group(feat_name, bins, labels):
        idx = fnames.index(feat_name)
        groups = defaultdict(list)
        for s in all_samples:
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
    
    group('pullback_depth', [(-0.20, -0.10), (-0.10, -0.06), (-0.06, -0.03), (-0.03, 0.0)],
          ['深度回调(10-20%)', '中度回调(6-10%)', '浅度回调(3-6%)', '微回调(0-3%)'])
    group('rebound_ret', [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 1.0)],
          ['弱反包(0-2%)', '中反包(2-5%)', '强反包(5-10%)', '超强反包(10%+)'])
    group('rebound_vol_vs_limit', [(0.0, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 5.0)],
          ['缩量反包(<0.8x)', '平量反包(0.8-1.0x)', '放量反包(1.0-1.3x)', '巨量反包(1.3x+)'])
    group('alignment_score', [(0, 1), (1, 2), (2, 3), (3, 4)],
          ['无共振(0)', '弱共振(1)', '中共振(2)', '强共振(3)'])
    group('pullback_vol_shrink', [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0)],
          ['缩量少(<30%)', '缩量一般(30-50%)', '缩量明显(50-70%)', '极度缩量(70%+)'])
    group('break_day_ret', [(-0.10, -0.03), (-0.03, 0.0), (0.0, 0.03), (0.03, 0.10)],
          ['断板大跌(3-10%)', '断板微跌(0-3%)', '断板小涨(0-3%)', '断板大涨(3%+)'])
    group('limit_up_style', [(-2, 0), (0, 1), (1, 2), (2, 3), (3, 5)],
          ['一字板(0)', '秒板(1)', '快速板(2)', '午后板(3)', '烂板(4+)'])
    group('trend_15m_bull', [(0, 1), (1, 2)], ['15m非多头', '15m多头'])
    group('trend_60m_bull', [(0, 1), (1, 2)], ['60m非多头', '60m多头'])


if __name__ == '__main__':
    main()
