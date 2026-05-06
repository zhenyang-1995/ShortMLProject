# -*- coding: utf-8 -*-
"""
扫描2026年4月：涨停后回调接近13日线，随后大涨的模式（v3修复边界条件）
"""
import sys, gzip, pickle, json, warnings
from datetime import date
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def is_main_board_from_stem(stem):
    code = stem.replace('_day', '').replace('sh_', '').replace('sz_', '')
    return code.startswith(('600', '601', '603', '605', '000', '001', '002', '003'))


def is_limit_up_normal(bar, prev_close):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    if 0.045 <= ret < 0.075:
        return False
    return ret >= 0.095


def compute_ma13(closes):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(12, len(arr)):
        ma[i] = arr[i-12:i+1].mean()
    return ma


def scan_pattern(day_bars, code):
    """扫描涨停后回调接近MA13的模式"""
    if len(day_bars) < 60:
        return []
    
    closes = [b.close for b in day_bars]
    ma13 = compute_ma13(closes)
    
    samples = []
    
    # 修复：只需要后面有5天数据计算最高收益+3天数据计算收盘收益
    for li in range(20, len(day_bars) - 8):
        limit_bar = day_bars[li]
        limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
        
        if limit_date.year != 2026 or limit_date.month != 4:
            continue
        
        prev_close = day_bars[li-1].close
        if not is_limit_up_normal(limit_bar, prev_close):
            continue
        
        # 涨停次日不能也是涨停
        if li + 1 >= len(day_bars):
            continue
        next_bar = day_bars[li + 1]
        if is_limit_up_normal(next_bar, limit_bar.close):
            continue
        
        # 回调期：涨停后1-10天，找最接近MA13的那天
        best_idx = None
        best_dist = float('inf')
        
        for ci in range(li + 1, min(li + 11, len(day_bars) - 5)):
            if np.isnan(ma13[ci]):
                continue
            price_vs_ma13 = closes[ci] / ma13[ci]
            # 接近MA13：收盘价在MA13的±7%范围内
            if not (0.93 <= price_vs_ma13 <= 1.07):
                continue
            dist = abs(price_vs_ma13 - 1.0)
            if dist < best_dist:
                best_dist = dist
                best_idx = ci
        
        if best_idx is None:
            continue
        
        close_bar = day_bars[best_idx]
        close_date = close_bar.dt.date() if hasattr(close_bar.dt, 'date') else close_bar.dt
        price_vs_ma13 = closes[best_idx] / ma13[best_idx]
        
        # 计算未来收益
        entry_price = close_bar.close
        max_ret_3d = max(day_bars[best_idx+1:best_idx+4], key=lambda b: b.high).high / entry_price - 1
        max_ret_5d = max(day_bars[best_idx+1:best_idx+6], key=lambda b: b.high).high / entry_price - 1
        max_ret_10d = max(day_bars[best_idx+1:best_idx+11], key=lambda b: b.high).high / entry_price - 1 if best_idx + 10 < len(day_bars) else None
        
        ret_3d_close = day_bars[best_idx+3].close / entry_price - 1 if best_idx + 3 < len(day_bars) else np.nan
        ret_5d_close = day_bars[best_idx+5].close / entry_price - 1 if best_idx + 5 < len(day_bars) else np.nan
        
        # 成功定义：5天最高>=10% 且 3天收盘>=3%
        is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
        
        pullback_low = min(b.low for b in day_bars[li+1:best_idx+1])
        pullback_depth = (pullback_low - limit_bar.close) / limit_bar.close
        pullback_days = best_idx - li
        
        limit_ma13 = ma13[li] if not np.isnan(ma13[li]) else None
        limit_vs_ma13 = limit_bar.close / limit_ma13 if limit_ma13 else None
        
        samples.append({
            'code': code,
            'limit_date': str(limit_date),
            'limit_close': limit_bar.close,
            'limit_vs_ma13': round(limit_vs_ma13, 4) if limit_vs_ma13 else None,
            'close_date': str(close_date),
            'close_price': close_bar.close,
            'price_vs_ma13': round(price_vs_ma13, 4),
            'pullback_depth': round(pullback_depth, 4),
            'pullback_days': pullback_days,
            'max_ret_3d': round(max_ret_3d, 4),
            'max_ret_5d': round(max_ret_5d, 4),
            'max_ret_10d': round(max_ret_10d, 4) if max_ret_10d is not None else None,
            'ret_3d_close': round(ret_3d_close, 4) if not np.isnan(ret_3d_close) else None,
            'ret_5d_close': round(ret_5d_close, 4) if not np.isnan(ret_5d_close) else None,
            'is_success': is_success,
            'limit_volume': limit_bar.vol,
            'close_volume': close_bar.vol,
            'limit_amount': limit_bar.amount,
            'close_amount': close_bar.amount,
        })
    
    return samples


def main():
    cache_dir = Path('data/cache')
    print("=== 扫描2026年4月：涨停后回调接近13日线模式 ===\n")
    
    stock_names = {}
    try:
        with open('data/stock_names.json', 'r', encoding='utf-8') as f:
            stock_names = json.load(f)
    except Exception:
        pass
    
    day_files = [p for p in cache_dir.glob('*_day.pkl.gz') if is_main_board_from_stem(p.stem)]
    print(f"共 {len(day_files)} 个主板个股缓存\n")
    
    all_samples = []
    for idx, df in enumerate(day_files):
        if idx % 500 == 0 and idx > 0:
            print(f"  已扫描 {idx} 只，找到 {len(all_samples)} 个样本...")
        try:
            bars = load_bars(df)
            if len(bars) < 60:
                continue
            code = df.stem.replace('_day', '').replace('sh_', '').replace('sz_', '')
            samples = scan_pattern(bars, code)
            for s in samples:
                s['name'] = stock_names.get(code, '')
            all_samples.extend(samples)
        except Exception as e:
            pass
    
    print(f"\n总样本数: {len(all_samples)}")
    
    success = [s for s in all_samples if s['is_success']]
    fail = [s for s in all_samples if not s['is_success']]
    
    print(f"成功样本（5天最高>=10%且3天收盘>=3%）: {len(success)}")
    print(f"失败样本: {len(fail)}")
    print(f"胜率: {len(success)/len(all_samples):.1%}" if all_samples else "N/A")
    
    if success:
        avg_max_3d = np.mean([s['max_ret_3d'] for s in success])
        avg_max_5d = np.mean([s['max_ret_5d'] for s in success])
        avg_max_10d = np.mean([s['max_ret_10d'] for s in success if s['max_ret_10d'] is not None])
        print(f"\n成功样本平均最大收益:")
        print(f"  3天最高: {avg_max_3d:.2%}")
        print(f"  5天最高: {avg_max_5d:.2%}")
        print(f"  10天最高: {avg_max_10d:.2%}")
    
    if fail:
        avg_max_3d_f = np.mean([s['max_ret_3d'] for s in fail])
        avg_max_5d_f = np.mean([s['max_ret_5d'] for s in fail])
        print(f"\n失败样本平均最大收益:")
        print(f"  3天最高: {avg_max_3d_f:.2%}")
        print(f"  5天最高: {avg_max_5d_f:.2%}")
    
    output = {
        'total': len(all_samples),
        'success_count': len(success),
        'fail_count': len(fail),
        'success_rate': len(success)/len(all_samples) if all_samples else 0,
        'samples': all_samples,
    }
    with open('limit_up_near_ma13_samples.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: limit_up_near_ma13_samples.json")
    
    # 打印成功样本
    print("\n" + "=" * 160)
    print(f"{'代码':<10} {'名称':<10} {'涨停日':<12} {'MA13日':<12} {'MA13位置':<10} {'涨停MA13':<10} {'回调深度':<10} {'回调天':<8} {'3天最高':<10} {'5天最高':<10} {'10天最高':<10} {'3天收盘':<10}")
    print("=" * 160)
    for s in sorted(success, key=lambda x: x['limit_date']):
        name = s['name'] if s['name'] else '-'
        print(f"{s['code']:<10} {name:<10} {s['limit_date']:<12} {s['close_date']:<12} "
              f"{s['price_vs_ma13']:<10.4f} {str(s['limit_vs_ma13']):<10} "
              f"{s['pullback_depth']:<10.2%} {s['pullback_days']:<8} "
              f"{s['max_ret_3d']:<10.2%} {s['max_ret_5d']:<10.2%} "
              f"{str(s['max_ret_10d']):<10} {s['ret_3d_close']:<10.2%}")
    
    print("\n--- 部分失败样本（按日期排序前50个）---")
    for s in sorted(fail, key=lambda x: x['limit_date'])[:50]:
        name = s['name'] if s['name'] else '-'
        print(f"{s['code']:<10} {name:<10} {s['limit_date']:<12} {s['close_date']:<12} "
              f"{s['price_vs_ma13']:<10.4f} {str(s['limit_vs_ma13']):<10} "
              f"{s['pullback_depth']:<10.2%} {s['pullback_days']:<8} "
              f"{s['max_ret_3d']:<10.2%} {s['max_ret_5d']:<10.2%} "
              f"{str(s['max_ret_10d']):<10} {s['ret_3d_close']:<10.2%}")


if __name__ == '__main__':
    main()
