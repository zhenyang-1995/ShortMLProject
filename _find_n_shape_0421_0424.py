# -*- coding: utf-8 -*-
"""
扫描2026年4月21-24日N字反包信号（含跌破MA20标注）
"""
import sys, gzip, pickle, json, warnings
from datetime import date
from pathlib import Path

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from features.n_shape_features import NShapeFeatureExtractor


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def is_main_board(code):
    if code.startswith(('sh_', 'sz_')):
        code = code[3:]
    return code.startswith(('600', '601', '603', '605', '000', '001', '002', '003'))


def is_limit_up_normal(bar, prev_close):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    if 0.045 <= ret < 0.075:
        return False
    return ret >= 0.095


def find_candidates(day_bars, code, target_dates):
    if len(day_bars) < 60:
        return []
    candidates = []
    for t_idx in range(30, len(day_bars) - 4):
        target_date = day_bars[t_idx].dt.date() if hasattr(day_bars[t_idx].dt, 'date') else day_bars[t_idx].dt
        if target_date not in target_dates:
            continue
        
        t_bar = day_bars[t_idx]
        if t_bar.close <= t_bar.open:
            continue
        
        for li in range(t_idx - 3, max(0, t_idx - 13), -1):
            if li < 1:
                continue
            limit_bar = day_bars[li]
            if not is_limit_up_normal(limit_bar, day_bars[li-1].close):
                continue
            if li + 1 > t_idx:
                continue
            break_bar = day_bars[li + 1]
            if is_limit_up_normal(break_bar, limit_bar.close):
                continue
            pullback = day_bars[li+1:t_idx]
            if len(pullback) < 2 or len(pullback) > 7:
                continue
            min_low = min(b.low for b in pullback)
            if min_low < limit_bar.low * 0.985:
                continue
            min_close = min(b.close for b in pullback)
            depth = (min_close - limit_bar.close) / limit_bar.close
            if depth < -0.18 or depth > -0.005:
                continue
            if t_bar.close < limit_bar.high * 0.98:
                continue
            candidates.append(t_idx)
            break
    return candidates


def main():
    cache_dir = Path('data/cache')
    target_dates = {date(2026, 4, 21), date(2026, 4, 22), date(2026, 4, 23), date(2026, 4, 24)}
    
    print("=== 扫描2026年4月21-24日 N字反包信号 ===\n")
    
    stock_names = {}
    try:
        with open('data/stock_names.json', 'r', encoding='utf-8') as f:
            stock_names = json.load(f)
    except Exception:
        pass
    
    model = None
    model_path = Path('data/training/n_shape_ranker.pkl')
    if model_path.exists():
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            model = data['model']
    
    extractor = NShapeFeatureExtractor()
    day_files = [p for p in cache_dir.glob('*_day.pkl.gz') if is_main_board(p.stem)]
    print(f"共 {len(day_files)} 个主板个股缓存\n")
    
    # 第一步：纯日线快速找候选
    print("[1/2] 纯日线快速扫描...")
    all_candidates = []
    for idx, df in enumerate(day_files):
        if idx % 500 == 0 and idx > 0:
            print(f"  已扫描 {idx} 只，找到 {len(all_candidates)} 个候选...")
        try:
            bars = load_bars(df)
            if len(bars) < 60:
                continue
            recent_amount = [b.amount for b in bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 30_000_000:
                continue
            code = df.stem.replace('_day', '').replace('sh_', '').replace('sz_', '')
            cands = find_candidates(bars, code, target_dates)
            for t_idx in cands:
                all_candidates.append({
                    'code': code,
                    'df': df,
                    't_idx': t_idx,
                    'bars': bars,
                })
        except Exception:
            pass
    
    print(f"\n  4/21-4/24 N字候选: {len(all_candidates)} 个")
    
    # 第二步：提取完整特征
    print("\n[2/2] 提取特征...")
    results = []
    for idx, cand in enumerate(all_candidates):
        if idx % 50 == 0 and idx > 0:
            print(f"  已处理 {idx}/{len(all_candidates)}...")
        
        code = cand['code']
        bars = cand['bars']
        t_idx = cand['t_idx']
        target_date = bars[t_idx].dt.date() if hasattr(bars[t_idx].dt, 'date') else bars[t_idx].dt
        
        # 加载5分钟数据
        min5_file = cand['df'].parent / cand['df'].name.replace('_day', '_min5')
        min5_bars = []
        if min5_file.exists():
            try:
                min5_bars = load_bars(min5_file)
            except Exception:
                pass
        
        nf = extractor.extract(code, bars, min5_bars if min5_bars else None, target_date, None)
        if nf is None:
            continue
        
        # 计算次日买入区间
        buy_zone_low = nf.t_close * 0.985
        buy_zone_high = nf.t_close * 1.005
        
        # 持有3天收益
        t1_bar = bars[t_idx + 1]
        exit_idx = min(t_idx + 3, len(bars) - 1)
        exit_bar = bars[exit_idx]
        entry_price = t1_bar.open * 1.001
        exit_price = exit_bar.close * 0.999
        actual_return = (exit_price - entry_price) / entry_price - 0.006
        
        score = 0.0
        if model is not None:
            X = nf.to_vector().reshape(1, -1)
            score = float(model.predict(X)[0])
        
        below_ma20 = "✓跌破" if nf.price_vs_ma20 < 1.0 else ""
        
        results.append({
            'code': code,
            'name': stock_names.get(code, ''),
            'date': str(target_date),
            'score': round(score, 4),
            'price_vs_ma20': round(nf.price_vs_ma20, 3),
            'below_ma20': below_ma20,
            'limit_date': str(nf.limit_up_date) if nf.limit_up_date else '',
            'limit_close': nf.limit_close,
            'pullback_depth': round(nf.pullback_depth, 4),
            'pullback_days': nf.pullback_days,
            't_close': nf.t_close,
            'rebound_ret': round(nf.rebound_ret, 4),
            'buy_zone_low': round(buy_zone_low, 2),
            'buy_zone_high': round(buy_zone_high, 2),
            't1_open': t1_bar.open,
            'actual_return_3d': round(actual_return, 4),
            'alignment_score': nf.alignment_score,
            'vol_ratio': round(nf.rebound_vol_vs_limit, 2),
        })
    
    print(f"\n  4/21-4/24 有效N字信号: {len(results)} 个")
    
    if len(results) == 0:
        print("未找到符合条件的个股")
        return
    
    results.sort(key=lambda x: (x['date'], -x['score']))
    
    print("\n" + "=" * 160)
    print(f"{'日期':<12} {'代码':<10} {'名称':<10} {'分数':<8} {'MA20位置':<10} {'跌破':<8} {'涨停日':<12} {'回调深度':<10} {'T日收':<8} {'次日开盘':<8} {'买入区间':<22} {'3天收益':<10} {'共振':<6}")
    print("=" * 160)
    
    for r in results:
        name = r['name'] if r['name'] else '-'
        print(f"{r['date']:<12} {r['code']:<10} {name:<10} {r['score']:<8.4f} "
              f"{r['price_vs_ma20']:<10.3f} {r['below_ma20']:<8} {r['limit_date']:<12} "
              f"{r['pullback_depth']:<10.2%} {r['t_close']:<8.2f} {r['t1_open']:<8.2f} "
              f"[{r['buy_zone_low']:.2f}, {r['buy_zone_high']:.2f}]  "
              f"{r['actual_return_3d']:<10.2%} {r['alignment_score']:<6}")
    
    output_file = 'n_shape_20260421_20260424.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("2026年4月21-24日 N字反包信号\n")
        f.write(f"总计: {len(results)} 个信号\n")
        f.write("=" * 160 + "\n")
        f.write(f"{'日期':<12} {'代码':<10} {'名称':<10} {'分数':<8} {'MA20位置':<10} {'跌破':<8} {'涨停日':<12} {'回调深度':<10} {'T日收':<8} {'次日开盘':<8} {'买入区间':<22} {'3天收益':<10} {'共振':<6}\n")
        f.write("=" * 160 + "\n")
        for r in results:
            name = r['name'] if r['name'] else '-'
            f.write(f"{r['date']:<12} {r['code']:<10} {name:<10} {r['score']:<8.4f} "
                    f"{r['price_vs_ma20']:<10.3f} {r['below_ma20']:<8} {r['limit_date']:<12} "
                    f"{r['pullback_depth']:<10.2%} {r['t_close']:<8.2f} {r['t1_open']:<8.2f} "
                    f"[{r['buy_zone_low']:.2f}, {r['buy_zone_high']:.2f}]  "
                    f"{r['actual_return_3d']:<10.2%} {r['alignment_score']:<6}\n")
    
    print(f"\n结果已保存到: {output_file}")
    
    # 统计
    below = [r for r in results if r['price_vs_ma20'] < 1.0]
    above = [r for r in results if r['price_vs_ma20'] >= 1.0]
    
    print(f"\n--- 统计 ---")
    print(f"跌破MA20 (<1.0): {len(below)} 个")
    print(f"高于MA20 (≥1.0): {len(above)} 个")
    
    for label, subset in [("跌破MA20", below), ("高于MA20", above)]:
        if len(subset) == 0:
            continue
        pos = sum(1 for r in subset if r['actual_return_3d'] >= 0.03)
        avg_ret = sum(r['actual_return_3d'] for r in subset) / len(subset)
        print(f"  [{label}] 胜率: {pos}/{len(subset)} = {pos/len(subset):.1%}, 平均收益: {avg_ret:.2%}")


if __name__ == '__main__':
    main()
