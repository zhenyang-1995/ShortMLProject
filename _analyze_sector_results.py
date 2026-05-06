# -*- coding: utf-8 -*-
"""分析真实行业vs代码前缀的分组效果差异"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

warnings.filterwarnings('ignore')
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

def is_limit_up(bar, prev_close, code):
    if prev_close <= 0: return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold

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

SECTOR_MAPPING = {}
sector_path = Path('data/cache/code_to_sector_from_zt.json')
if sector_path.exists():
    with open(sector_path, 'r', encoding='utf-8') as f:
        SECTOR_MAPPING = json.load(f)

def scan_gold_signals(years):
    cache_dir = Path('data/cache')
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    results = []
    for idx, p in enumerate(day_files):
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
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
                    'has_real_sector': code in SECTOR_MAPPING,
                })
    return results

# 只扫描2026年测试信号
test_signals = scan_gold_signals([2026])
print(f"2026年测试信号: {len(test_signals)}")

# 统计真实行业覆盖率
real_count = sum(1 for s in test_signals if s['has_real_sector'])
print(f"真实行业覆盖率: {real_count}/{len(test_signals)} ({real_count/len(test_signals)*100:.1f}%)")

# 同地区>=4只的26只信号详情
region_stats = defaultdict(list)
for s in test_signals:
    region_stats[s['buy_date']].append(s['region'])

region_filtered = []
for s in test_signals:
    c = Counter(region_stats.get(s['buy_date'], []))
    if c.get(s['region'], 0) >= 4:
        region_filtered.append(s)

print(f"\n=== 同地区>=4只 ({len(region_filtered)}只) ===")
for s in region_filtered:
    sector_flag = "【真】" if s['has_real_sector'] else "【假】"
    print(f"  {s['buy_date']} {s['code']} region={s['region']} sector={s['sector']}{sector_flag} 3d={s['close_3d']:+.2%} success={s['is_success']}")

# 统计同地区>=4只的分组分布
print(f"\n同地区>=4只的region分布:")
region_groups = defaultdict(list)
for s in region_filtered:
    region_groups[s['region']].append(s)
for r, signals in sorted(region_groups.items()):
    wins = sum(1 for s in signals if s['is_success'])
    avg_3d = np.mean([s['close_3d'] for s in signals])
    real_pct = sum(1 for s in signals if s['has_real_sector']) / len(signals) * 100
    print(f"  {r}: {len(signals)}只 胜率{wins/len(signals):.1%} 3天收益{avg_3d:+.2%} 真实行业覆盖{real_pct:.0f}%")

# 同行业>=4只的9只信号详情
sector_stats = defaultdict(list)
for s in test_signals:
    sector_stats[s['buy_date']].append(s['sector'])

sector_filtered = []
for s in test_signals:
    c = Counter(sector_stats.get(s['buy_date'], []))
    if c.get(s['sector'], 0) >= 4:
        sector_filtered.append(s)

print(f"\n=== 同行业>=4只 ({len(sector_filtered)}只) ===")
for s in sector_filtered:
    sector_flag = "【真】" if s['has_real_sector'] else "【假】"
    print(f"  {s['buy_date']} {s['code']} region={s['region']} sector={s['sector']}{sector_flag} 3d={s['close_3d']:+.2%} success={s['is_success']}")

# 统计同行业>=4只的分组分布
print(f"\n同行业>=4只的sector分布:")
sector_groups = defaultdict(list)
for s in sector_filtered:
    sector_groups[s['sector']].append(s)
for sector, signals in sorted(sector_groups.items()):
    wins = sum(1 for s in signals if s['is_success'])
    avg_3d = np.mean([s['close_3d'] for s in signals])
    real_pct = sum(1 for s in signals if s['has_real_sector']) / len(signals) * 100
    print(f"  {sector}: {len(signals)}只 胜率{wins/len(signals):.1%} 3天收益{avg_3d:+.2%} 真实行业覆盖{real_pct:.0f}%")

# 分析：哪些是同地区但不是同行业的
print(f"\n=== 同地区>=4只 但 同行业<4只 的信号 ===")
region_only = [s for s in region_filtered if s not in sector_filtered]
print(f"数量: {len(region_only)}")
for s in region_only[:10]:
    sector_flag = "【真】" if s['has_real_sector'] else "【假】"
    print(f"  {s['buy_date']} {s['code']} region={s['region']} sector={s['sector']}{sector_flag} 3d={s['close_3d']:+.2%}")

# 分析：为什么同行业效果差？看真实行业的粒度
print(f"\n=== 所有信号的真实行业分布TOP20 ===")
real_sectors = [s['sector'] for s in test_signals if s['has_real_sector']]
sector_counter = Counter(real_sectors)
for sector, count in sector_counter.most_common(20):
    print(f"  {sector}: {count}只")
