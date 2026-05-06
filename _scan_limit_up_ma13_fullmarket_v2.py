# -*- coding: utf-8 -*-
"""
全市场扫描：涨停后回调接近13日线模式（含300/688，排除主板ST）
扫描范围：2026年1月1日 - 数据最新日期
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from datetime import date
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def get_limit_up_threshold(code):
    """根据代码返回涨停判断阈值"""
    if code.startswith(('300', '301', '688', '689')):
        return 0.19  # 创业板/科创板 20%
    return 0.095  # 主板 10%


def get_board(code):
    if code.startswith(('300', '301')):
        return '创业板'
    if code.startswith(('688', '689')):
        return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')):
        return '主板'
    return '其他'


def is_limit_up(bar, prev_close, code):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    threshold = get_limit_up_threshold(code)
    # 排除创业板的10%（创业板也可能有10%涨停，但比较少见）
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold


def compute_ma13(closes):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(12, len(arr)):
        ma[i] = arr[i-12:i+1].mean()
    return ma


def scan_pattern(day_bars, code):
    if len(day_bars) < 80:
        return []
    
    closes = [b.close for b in day_bars]
    ma13 = compute_ma13(closes)
    
    samples = []
    
    for li in range(20, len(day_bars) - 8):
        limit_bar = day_bars[li]
        limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
        
        if limit_date.year != 2026:
            continue
        
        prev_close = day_bars[li-1].close
        if not is_limit_up(limit_bar, prev_close, code):
            continue
        
        # 涨停次日不能也是涨停
        if li + 1 >= len(day_bars):
            continue
        next_bar = day_bars[li + 1]
        if is_limit_up(next_bar, limit_bar.close, code):
            continue
        
        # 回调期：涨停后1-10天，找最接近MA13的那天
        best_idx = None
        best_dist = float('inf')
        
        for ci in range(li + 1, min(li + 11, len(day_bars) - 5)):
            if np.isnan(ma13[ci]):
                continue
            price_vs_ma13 = closes[ci] / ma13[ci]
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
        
        entry_price = close_bar.close
        max_ret_3d = max(day_bars[best_idx+1:best_idx+4], key=lambda b: b.high).high / entry_price - 1
        max_ret_5d = max(day_bars[best_idx+1:best_idx+6], key=lambda b: b.high).high / entry_price - 1
        max_ret_10d = max(day_bars[best_idx+1:best_idx+11], key=lambda b: b.high).high / entry_price - 1 if best_idx + 10 < len(day_bars) else None
        
        ret_3d_close = day_bars[best_idx+3].close / entry_price - 1 if best_idx + 3 < len(day_bars) else np.nan
        ret_5d_close = day_bars[best_idx+5].close / entry_price - 1 if best_idx + 5 < len(day_bars) else np.nan
        
        is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
        
        pullback_low = min(b.low for b in day_bars[li+1:best_idx+1])
        pullback_depth = (pullback_low - limit_bar.close) / limit_bar.close
        pullback_days = best_idx - li
        
        limit_ma13 = ma13[li] if not np.isnan(ma13[li]) else None
        limit_vs_ma13 = limit_bar.close / limit_ma13 if limit_ma13 else None
        
        samples.append({
            'code': code,
            'market': 'sz' if code.startswith(('000', '001', '002', '003', '300', '301')) else 'sh',
            'board': get_board(code),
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
    print("=== 全市场扫描：涨停后回调接近13日线模式（2026全年）===\n")
    
    # 直接从缓存目录获取所有股票代码
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    
    all_codes = []
    for p in day_files:
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '')
        board = get_board(code)
        if board in ('主板', '创业板', '科创板'):
            all_codes.append((code, p))
    
    print(f"有缓存的股票数: {len(all_codes)}")
    
    main_board = sum(1 for c, _ in all_codes if get_board(c) == '主板')
    cyb = sum(1 for c, _ in all_codes if get_board(c) == '创业板')
    kcb = sum(1 for c, _ in all_codes if get_board(c) == '科创板')
    print(f"  主板: {main_board}")
    print(f"  创业板: {cyb}")
    print(f"  科创板: {kcb}\n")
    
    stock_names = {}
    try:
        with open('data/stock_names_all.json', 'r', encoding='utf-8') as f:
            stock_names = json.load(f)
    except Exception:
        pass
    
    # 扫描
    all_samples = []
    for idx, (code, df) in enumerate(all_codes):
        if idx % 500 == 0 and idx > 0:
            print(f"  已扫描 {idx}/{len(all_codes)}，找到 {len(all_samples)} 个样本...")
        
        try:
            bars = load_bars(df)
            if len(bars) < 80:
                continue
            
            # 过滤低成交额
            recent_amount = [b.amount for b in bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 30_000_000:
                continue
            
            samples = scan_pattern(bars, code)
            for s in samples:
                s['name'] = stock_names.get(code, '')
            all_samples.extend(samples)
        except Exception:
            pass
    
    print(f"\n{'='*60}")
    print(f"总样本数: {len(all_samples)}")
    
    success = [s for s in all_samples if s['is_success']]
    fail = [s for s in all_samples if not s['is_success']]
    
    print(f"成功样本: {len(success)}")
    print(f"失败样本: {len(fail)}")
    print(f"胜率: {len(success)/len(all_samples):.1%}" if all_samples else "N/A")
    
    if success:
        avg_max_3d = np.mean([s['max_ret_3d'] for s in success])
        avg_max_5d = np.mean([s['max_ret_5d'] for s in success])
        print(f"\n成功样本平均最大收益:")
        print(f"  3天最高: {avg_max_3d:.2%}")
        print(f"  5天最高: {avg_max_5d:.2%}")
    
    if fail:
        avg_max_3d_f = np.mean([s['max_ret_3d'] for s in fail])
        avg_max_5d_f = np.mean([s['max_ret_5d'] for s in fail])
        print(f"\n失败样本平均最大收益:")
        print(f"  3天最高: {avg_max_3d_f:.2%}")
        print(f"  5天最高: {avg_max_5d_f:.2%}")
    
    # 按板块统计
    print(f"\n{'='*60}")
    print("按板块统计")
    print(f"{'='*60}")
    for board in ['主板', '创业板', '科创板']:
        subset = [s for s in all_samples if s['board'] == board]
        if len(subset) == 0:
            continue
        pos = sum(1 for s in subset if s['is_success'])
        print(f"  {board}: {pos}/{len(subset)} = {pos/len(subset):.1%}")
    
    # 保存
    output = {
        'total': len(all_samples),
        'success_count': len(success),
        'fail_count': len(fail),
        'success_rate': len(success)/len(all_samples) if all_samples else 0,
        'board_breakdown': {
            '主板': {'total': len([s for s in all_samples if s['board'] == '主板']), 
                    'success': sum(1 for s in all_samples if s['board'] == '主板' and s['is_success'])},
            '创业板': {'total': len([s for s in all_samples if s['board'] == '创业板']), 
                     'success': sum(1 for s in all_samples if s['board'] == '创业板' and s['is_success'])},
            '科创板': {'total': len([s for s in all_samples if s['board'] == '科创板']), 
                     'success': sum(1 for s in all_samples if s['board'] == '科创板' and s['is_success'])},
        },
        'samples': all_samples,
    }
    with open('limit_up_ma13_fullmarket_samples.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: limit_up_ma13_fullmarket_samples.json")
    
    # 打印成功样本
    print("\n" + "=" * 150)
    print(f"{'代码':<10} {'名称':<10} {'板块':<8} {'涨停日':<12} {'MA13日':<12} {'MA13位置':<10} {'回调深度':<10} {'回调天':<8} {'3天最高':<10} {'5天最高':<10} {'3天收盘':<10}")
    print("=" * 150)
    for s in sorted(success, key=lambda x: x['limit_date']):
        name = s['name'] if s['name'] else '-'
        print(f"{s['code']:<10} {name:<10} {s['board']:<8} {s['limit_date']:<12} {s['close_date']:<12} "
              f"{s['price_vs_ma13']:<10.4f} {s['pullback_depth']:<10.2%} {s['pullback_days']:<8} "
              f"{s['max_ret_3d']:<10.2%} {s['max_ret_5d']:<10.2%} {s['ret_3d_close']:<10.2%}")


if __name__ == '__main__':
    main()
