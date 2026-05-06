# -*- coding: utf-8 -*-
"""
改进版扫描：允许短暂跌破涨停低点洗盘，但收盘价收回，回调深度放宽
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from collections import defaultdict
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

# ------------------------------------------------------------------
# 参数（改进条件）
# ------------------------------------------------------------------
MA_WINDOWS = [3, 5, 7, 10, 13]
# 新条件：允许短暂跌破涨停低点洗盘，但收盘价收回
BREAK_LOW_PCT = 0.02       # 盘中/期间曾跌破涨停低点 2% 以上（洗盘）
RECLAIM_PCT = 0.99         # ci日收盘价 >= 涨停低点 × 0.99（收回）
DEPTH_MIN = -0.18          # 回调深度下限（-18%）
DEPTH_MAX = -0.02          # 回调深度上限（-2%，即至少回调2%）
MA_RANGE = (0.93, 1.07)
YEAR = 2026

# ------------------------------------------------------------------
# 全市场扫描
# ------------------------------------------------------------------
cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))

results = []
stats = defaultdict(lambda: {'count': 0, 'success_3d': 0, 'success_5d': 0, 'total_3d_ret': 0, 'total_5d_ret': 0})

print(f"扫描 {len(day_files)} 只股票...")
print(f"改进条件：曾跌破涨停低≥{BREAK_LOW_PCT:.0%} + 收盘收回≥{RECLAIM_PCT:.0%} + 回调深度[{DEPTH_MIN:.0%},{DEPTH_MAX:.0%}] + 靠近MA")

for idx, p in enumerate(day_files):
    if idx % 1000 == 0 and idx > 0:
        print(f"  已扫 {idx} 只，找到 {len(results)} 个信号...")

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

    recent_amount = np.array([b.amount for b in bars[-20:]])
    if np.mean(recent_amount) < 30_000_000:
        continue

    closes = np.array([b.close for b in bars], dtype=float)
    lows = np.array([b.low for b in bars], dtype=float)
    n = len(bars)

    mas = {w: ma_vec(closes, w) for w in MA_WINDOWS}

    prev_closes = np.roll(closes, 1)
    prev_closes[0] = closes[0]
    limit_mask = np.zeros(n, dtype=bool)
    for i in range(1, n):
        ret = (closes[i] - prev_closes[i]) / prev_closes[i]
        if code.startswith(('300', '301', '688', '689')):
            if ret >= 0.19 and not (0.09 <= ret < 0.13):
                limit_mask[i] = True
        else:
            if ret >= 0.095:
                limit_mask[i] = True

    dates = np.array([b.dt.year if hasattr(b.dt, 'year') else int(str(b.dt)[:4]) for b in bars])

    for li in range(1, n - 8):
        if dates[li] != YEAR or not limit_mask[li]:
            continue
        if li + 1 < n and limit_mask[li + 1]:
            continue

        limit_bar = bars[li]
        limit_low = limit_bar.low
        limit_close = limit_bar.close

        for ci in range(li + 1, min(li + 12, n - 5)):
            pullback_bars = bars[li + 1:ci + 1]
            if len(pullback_bars) < 2:
                continue

            pullback_low = min(b.low for b in pullback_bars)
            pullback_close_low = min(b.close for b in pullback_bars)

            # 条件1：期间曾跌破涨停低点 × (1 - BREAK_LOW_PCT) 以上（洗盘动作）
            if pullback_low >= limit_low * (1 - BREAK_LOW_PCT):
                continue

            # 条件2：ci日收盘价 >= 涨停低点 × RECLAIM_PCT（收回支撑）
            if closes[ci] < limit_low * RECLAIM_PCT:
                continue

            # 条件3：回调深度在 [-18%, -2%] 之间
            depth = (pullback_close_low - limit_close) / limit_close
            if not (DEPTH_MIN <= depth <= DEPTH_MAX):
                continue

            # 条件4：靠近某条MA
            best_w = None
            best_dist = float('inf')
            for w in MA_WINDOWS:
                if np.isnan(mas[w][ci]):
                    continue
                ratio = closes[ci] / mas[w][ci]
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

            future_3d = bars[buy_idx + 1:buy_idx + 4]
            future_5d = bars[buy_idx + 1:buy_idx + 6]
            max_3d = max(b.high for b in future_3d) / buy_price - 1 if future_3d else 0
            max_5d = max(b.high for b in future_5d) / buy_price - 1 if future_5d else 0
            close_3d = bars[buy_idx + 3].close / buy_price - 1 if buy_idx + 3 < n else 0
            close_5d = bars[buy_idx + 5].close / buy_price - 1 if buy_idx + 5 < n else 0

            is_success_3d = close_3d >= 0.03
            is_success_5d = (max_5d >= 0.10) and (close_3d >= 0.03)

            results.append({
                'code': code, 'board': board,
                'limit_date': str(limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt),
                'target_date': str(bars[ci].dt.date() if hasattr(bars[ci].dt, 'date') else bars[ci].dt),
                'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                'ma_window': best_w,
                'price_vs_ma': round(closes[ci] / mas[best_w][ci], 4),
                'pullback_low_ratio': round(pullback_low / limit_low, 4),
                'pullback_close_low_ratio': round(pullback_close_low / limit_low, 4),
                'pullback_days': ci - li,
                'depth': round(depth, 4),
                'max_3d': round(max_3d, 4), 'max_5d': round(max_5d, 4),
                'close_3d': round(close_3d, 4), 'close_5d': round(close_5d, 4),
                'is_success_3d': is_success_3d, 'is_success_5d': is_success_5d,
            })

            stats[best_w]['count'] += 1
            if is_success_3d: stats[best_w]['success_3d'] += 1
            if is_success_5d: stats[best_w]['success_5d'] += 1
            stats[best_w]['total_3d_ret'] += close_3d
            stats[best_w]['total_5d_ret'] += close_5d

print(f"\n{'='*70}")
print(f"改进版扫描结果 (洗盘收回 + 深度放宽 + 靠近MA)")
print(f"{'='*70}")
print(f"总信号数: {len(results)}")

if not results:
    print("无符合条件的信号")
    sys.exit(0)

print(f"\n{'均线':<6} {'信号数':>8} {'3天胜率':>10} {'5天胜率':>10} {'3天均收益':>12} {'5天均收益':>12}")
print("-" * 65)
for w in MA_WINDOWS:
    s = stats[w]
    if s['count'] == 0: continue
    wr_3d = s['success_3d'] / s['count']
    wr_5d = s['success_5d'] / s['count']
    avg_3d = s['total_3d_ret'] / s['count']
    avg_5d = s['total_5d_ret'] / s['count']
    print(f"MA{w:<4} {s['count']:>8} {wr_3d:>9.1%} {wr_5d:>9.1%} {avg_3d:>+11.2%} {avg_5d:>+11.2%}")

success_3d = sum(1 for r in results if r['is_success_3d'])
success_5d = sum(1 for r in results if r['is_success_5d'])
print(f"\n{'合计':<6} {len(results):>8} {success_3d/len(results):>9.1%} {success_5d/len(results):>9.1%} "
      f"{np.mean([r['close_3d'] for r in results]):>+11.2%} {np.mean([r['close_5d'] for r in results]):>+11.2%}")

# 深度分组统计
print(f"\n{'='*70}")
print("按回调深度分组统计")
print(f"{'='*70}")
depth_bins = [(-0.20, -0.10, '深度(10-20%)'), (-0.10, -0.06, '中度(6-10%)'), (-0.06, -0.04, '偏深(4-6%)'), (-0.04, -0.02, '中等(2-4%)')]
for lo, hi, name in depth_bins:
    subset = [r for r in results if lo <= r['depth'] < hi]
    if not subset: continue
    wr3 = sum(1 for r in subset if r['is_success_3d']) / len(subset)
    wr5 = sum(1 for r in subset if r['is_success_5d']) / len(subset)
    avg3 = np.mean([r['close_3d'] for r in subset])
    avg5 = np.mean([r['close_5d'] for r in subset])
    print(f"{name:<12} n={len(subset):>4} 3天胜={wr3:>5.1%} 5天胜={wr5:>5.1%} 3天均={avg3:>+6.2%} 5天均={avg5:>+6.2%}")

print(f"\n{'='*70}")
print("最近10个信号")
print(f"{'='*70}")
results.sort(key=lambda x: x['buy_date'], reverse=True)
for r in results[:10]:
    print(f"{r['code']} | 涨停:{r['limit_date']} | 买入:{r['buy_date']} | "
          f"MA{r['ma_window']} 贴合{r['price_vs_ma']} | 深度:{r['depth']:.1%} | "
          f"3天:{r['close_3d']:+.1%} | 5天:{r['close_5d']:+.1%}")

with open('pullback_v2_washout_signals.json', 'w', encoding='utf-8') as f:
    json.dump({'stats': {f'MA{k}': dict(v) for k, v in stats.items()}, 'signals': results}, f, ensure_ascii=False, indent=2)
print(f"\n结果已保存: pullback_v2_washout_signals.json")
