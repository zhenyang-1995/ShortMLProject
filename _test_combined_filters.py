# -*- coding: utf-8 -*-
"""
测试组合过滤效果：
1. 同代码前缀>=4只 + 同行业>=2只
2. 同行业>=2只（单独）
3. 各种组合
"""
import sys, gzip, pickle, json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

sys.path.insert(0, 'src')
from data.tdx_parser import Bar

def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)

def get_board(code):
    if code.startswith(('300', '301')): return '创业板'
    if code.startswith(('688', '689')): return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')): return '主板'
    return '其他'

def ma_vec(arr, w):
    c = np.cumsum(arr, dtype=float)
    c[w:] = c[w:] - c[:-w]
    out = np.full_like(arr, np.nan)
    out[w-1:] = c[w-1:] / w
    return out

MA_WINDOWS = [3, 5, 7, 10, 13]
BREAK_LOW_PCT = 0.02
RECLAIM_PCT = 0.99
DEPTH_MIN = -0.06
DEPTH_MAX = -0.04
MA_RANGE = (0.93, 1.07)

# 加载映射
SECTOR_MAPPING = {}
with open('data/cache/code_to_sector_tushare.json', 'r', encoding='utf-8') as f:
    SECTOR_MAPPING = json.load(f)
ST_CODES = set()
with open('data/cache/st_codes_tushare.json', 'r', encoding='utf-8') as f:
    ST_CODES = set(json.load(f))

def scan_gold_signals(years):
    cache_dir = Path('data/cache')
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    results = []
    for idx, p in enumerate(day_files):
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        if code in ST_CODES:
            continue
        board = get_board(code)
        if board not in ('主板', '创业板', '科创板'):
            continue
        try:
            bars = load_bars(p)
        except Exception:
            continue
        if len(bars) < 80:
            continue
        dates = np.array([b.dt.year if hasattr(b.dt, 'year') else int(str(b.dt)[:4]) for b in bars])
        if not any(np.any(dates == y) for y in years):
            continue
        recent_amount = np.array([b.amount for b in bars[-20:]])
        if np.mean(recent_amount) < 30_000_000:
            continue
        closes = np.array([b.close for b in bars], dtype=float)
        n = len(bars)
        mas_all = {
            3: ma_vec(closes, 3), 5: ma_vec(closes, 5), 7: ma_vec(closes, 7),
            10: ma_vec(closes, 10), 13: ma_vec(closes, 13), 20: ma_vec(closes, 20), 60: ma_vec(closes, 60),
        }
        prev_closes = np.roll(closes, 1)
        prev_closes[0] = closes[0]
        for li in range(1, n - 8):
            if dates[li] not in years:
                continue
            ret = (closes[li] - prev_closes[li]) / prev_closes[li]
            is_limit = False
            if code.startswith(('300', '301', '688', '689')):
                if ret >= 0.19 and not (0.09 <= ret < 0.13):
                    is_limit = True
            else:
                if ret >= 0.095:
                    is_limit = True
            if not is_limit:
                continue
            if li + 1 < n:
                ret2 = (closes[li + 1] - closes[li]) / closes[li]
                if (code.startswith(('300', '301', '688', '689')) and ret2 >= 0.19) or \
                   (not code.startswith(('300', '301', '688', '689')) and ret2 >= 0.095):
                    continue
            limit_bar = bars[li]
            limit_low = limit_bar.low
            limit_close = limit_bar.close
            for ci in range(li + 1, min(li + 12, n - 5)):
                pullback_bars = bars[li + 1:ci + 1]
                if len(pullback_bars) < 2:
                    continue
                pullback_low = min(b.low for b in pullback_bars)
                if pullback_low >= limit_low * (1 - BREAK_LOW_PCT):
                    continue
                if closes[ci] < limit_low * RECLAIM_PCT:
                    continue
                depth = (min(b.close for b in pullback_bars) - limit_close) / limit_close
                if not (DEPTH_MIN <= depth <= DEPTH_MAX):
                    continue
                best_w = None
                best_dist = float('inf')
                for w in MA_WINDOWS:
                    if np.isnan(mas_all[w][ci]):
                        continue
                    ratio = closes[ci] / mas_all[w][ci]
                    if MA_RANGE[0] <= ratio <= MA_RANGE[1]:
                        dist = abs(ratio - 1.0)
                        if dist < best_dist:
                            best_dist = dist
                            best_w = w
                if best_w is None:
                    continue
                buy_idx = ci + 1
                if buy_idx >= n:
                    continue
                buy_price = bars[buy_idx].open
                if buy_price <= 0:
                    continue
                close_3d = bars[buy_idx + 3].close / buy_price - 1 if buy_idx + 3 < n else np.nan
                close_5d = bars[buy_idx + 5].close / buy_price - 1 if buy_idx + 5 < n else np.nan
                is_success = (close_3d >= 0.03) if not np.isnan(close_3d) else False
                sector = SECTOR_MAPPING.get(code, code[:3])
                results.append({
                    'code': code, 'board': board, 'year': int(dates[li]),
                    'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                    'is_success': is_success,
                    'close_3d': close_3d, 'close_5d': close_5d,
                    'region': code[:3],
                    'sector': sector,
                })
    return results

# 只扫描2026年测试信号
test_signals = scan_gold_signals([2026])
print(f"2026年测试信号: {len(test_signals)} (已过滤ST)")

def evaluate(name, signals):
    if not signals:
        print(f"[{name}] 无信号")
        return
    wins = [s for s in signals if s['is_success']]
    avg_3d = np.nanmean([s['close_3d'] for s in signals])
    avg_5d = np.nanmean([s['close_5d'] for s in signals])
    print(f"[{name}] 信号:{len(signals)} 胜率:{len(wins)/len(signals):.1%} "
          f"3天:{avg_3d:+.2%} 5天:{avg_5d:+.2%}")

# 预计算统计
region_stats = defaultdict(list)
sector_stats = defaultdict(list)
for s in test_signals:
    region_stats[s['buy_date']].append(s['region'])
    sector_stats[s['buy_date']].append(s['sector'])

print(f"\n{'='*70}")
print("组合过滤效果对比")
print(f"{'='*70}")

# 基线
evaluate("基线(纯规则)", test_signals)

# 同地区
for min_r in [2, 3, 4]:
    filtered = []
    for s in test_signals:
        c = Counter(region_stats.get(s['buy_date'], []))
        if c.get(s['region'], 0) >= min_r:
            filtered.append(s)
    evaluate(f"同地区>={min_r}", filtered)

# 同行业
for min_s in [2, 3, 4]:
    filtered = []
    for s in test_signals:
        c = Counter(sector_stats.get(s['buy_date'], []))
        if c.get(s['sector'], 0) >= min_s:
            filtered.append(s)
    evaluate(f"同行业>={min_s}", filtered)

# 组合：同地区>=4 + 同行业>=2
combined = []
for s in test_signals:
    cr = Counter(region_stats.get(s['buy_date'], []))
    cs = Counter(sector_stats.get(s['buy_date'], []))
    if cr.get(s['region'], 0) >= 4 and cs.get(s['sector'], 0) >= 2:
        combined.append(s)
evaluate("同地区>=4 + 同行业>=2", combined)

# 组合：同地区>=3 + 同行业>=2
combined2 = []
for s in test_signals:
    cr = Counter(region_stats.get(s['buy_date'], []))
    cs = Counter(sector_stats.get(s['buy_date'], []))
    if cr.get(s['region'], 0) >= 3 and cs.get(s['sector'], 0) >= 2:
        combined2.append(s)
evaluate("同地区>=3 + 同行业>=2", combined2)

# 组合：同地区>=4 OR 同行业>=2
combined_or = []
for s in test_signals:
    cr = Counter(region_stats.get(s['buy_date'], []))
    cs = Counter(sector_stats.get(s['buy_date'], []))
    if cr.get(s['region'], 0) >= 4 or cs.get(s['sector'], 0) >= 2:
        combined_or.append(s)
evaluate("同地区>=4 OR 同行业>=2", combined_or)

# 打印组合信号的详情
print(f"\n{'='*70}")
print("同地区>=4 + 同行业>=2 的信号详情")
print(f"{'='*70}")
for s in combined:
    print(f"  {s['buy_date']} {s['code']} region={s['region']} sector={s['sector']} 3d={s['close_3d']:+.2%} win={s['is_success']}")
