# -*- coding: utf-8 -*-
"""
扫描：回调到涨停最低点上方0-4%，且靠近MA3/5/7/10/13的票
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
# 参数
# ------------------------------------------------------------------
MA_WINDOWS = [3, 5, 7, 10, 13]
PULLBACK_LOW_MIN = 1.00   # 回调低点 >= 涨停低点 × 1.00（不破低）
PULLBACK_LOW_MAX = 1.04   # 回调低点 <= 涨停低点 × 1.04（上方不超过4%）
MA_RANGE = (0.93, 1.07)   # 收盘价/均线在0.93~1.07之间
YEAR = 2026

# ------------------------------------------------------------------
# 全市场扫描
# ------------------------------------------------------------------
cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))

results = []
stats = defaultdict(lambda: {'count': 0, 'success_3d': 0, 'success_5d': 0, 'total_3d_ret': 0, 'total_5d_ret': 0})

print(f"扫描 {len(day_files)} 只股票，寻找复合信号...")
print(f"条件：回调低点在涨停最低点上方0-4%，且靠近MA{MA_WINDOWS}\n")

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

    # 预计算均线
    mas = {w: ma_vec(closes, w) for w in MA_WINDOWS}

    # 找涨停日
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
            continue  # 连板跳过

        limit_bar = bars[li]
        limit_low = limit_bar.low

        # 在li+1到li+11之间找回调低点，要求低点在涨停最低点上方0-4%
        for ci in range(li + 1, min(li + 12, n - 5)):
            # 计算ci日之前的回调段低点
            pullback_bars = bars[li + 1:ci + 1]
            if len(pullback_bars) < 2:
                continue

            pullback_low = min(b.low for b in pullback_bars)
            low_ratio = pullback_low / limit_low if limit_low > 0 else 999

            # 条件1：回调低点在涨停最低点上方0-4%
            if not (PULLBACK_LOW_MIN <= low_ratio <= PULLBACK_LOW_MAX):
                continue

            # 条件2：ci日收盘价靠近某条MA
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

            # T+1买入，计算未来收益
            buy_idx = ci + 1
            if buy_idx >= n:
                continue

            buy_price = bars[buy_idx].open
            if buy_price <= 0:
                continue

            # 3天和5天收益
            future_3d = bars[buy_idx + 1:buy_idx + 4]
            future_5d = bars[buy_idx + 1:buy_idx + 6]
            max_3d = max(b.high for b in future_3d) / buy_price - 1 if future_3d else 0
            max_5d = max(b.high for b in future_5d) / buy_price - 1 if future_5d else 0
            close_3d = bars[buy_idx + 3].close / buy_price - 1 if buy_idx + 3 < n else 0
            close_5d = bars[buy_idx + 5].close / buy_price - 1 if buy_idx + 5 < n else 0

            is_success_3d = close_3d >= 0.03
            is_success_5d = (max_5d >= 0.10) and (close_3d >= 0.03)

            results.append({
                'code': code,
                'board': board,
                'limit_date': str(limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt),
                'target_date': str(bars[ci].dt.date() if hasattr(bars[ci].dt, 'date') else bars[ci].dt),
                'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                'ma_window': best_w,
                'price_vs_ma': round(closes[ci] / mas[best_w][ci], 4),
                'pullback_low_ratio': round(low_ratio, 4),
                'pullback_days': ci - li,
                'max_3d': round(max_3d, 4),
                'max_5d': round(max_5d, 4),
                'close_3d': round(close_3d, 4),
                'close_5d': round(close_5d, 4),
                'is_success_3d': is_success_3d,
                'is_success_5d': is_success_5d,
            })

            stats[best_w]['count'] += 1
            if is_success_3d:
                stats[best_w]['success_3d'] += 1
            if is_success_5d:
                stats[best_w]['success_5d'] += 1
            stats[best_w]['total_3d_ret'] += close_3d
            stats[best_w]['total_5d_ret'] += close_5d

print(f"\n{'='*70}")
print(f"复合信号扫描结果 (回调低点在涨停最低点上方0-4% + 靠近MA)")
print(f"{'='*70}")
print(f"总信号数: {len(results)}")

if not results:
    print("无符合条件的信号")
    sys.exit(0)

# 按MA分组统计
print(f"\n{'均线':<6} {'信号数':>8} {'3天胜率':>10} {'5天胜率':>10} {'3天均收益':>12} {'5天均收益':>12}")
print("-" * 65)
for w in MA_WINDOWS:
    s = stats[w]
    if s['count'] == 0:
        continue
    wr_3d = s['success_3d'] / s['count']
    wr_5d = s['success_5d'] / s['count']
    avg_3d = s['total_3d_ret'] / s['count']
    avg_5d = s['total_5d_ret'] / s['count']
    print(f"MA{w:<4} {s['count']:>8} {wr_3d:>9.1%} {wr_5d:>9.1%} {avg_3d:>+11.2%} {avg_5d:>+11.2%}")

# 全量统计
success_3d = sum(1 for r in results if r['is_success_3d'])
success_5d = sum(1 for r in results if r['is_success_5d'])
print(f"\n{'合计':<6} {len(results):>8} {success_3d/len(results):>9.1%} {success_5d/len(results):>9.1%} "
      f"{np.mean([r['close_3d'] for r in results]):>+11.2%} {np.mean([r['close_5d'] for r in results]):>+11.2%}")

# 近期信号（最近10个）
print(f"\n{'='*70}")
print("最近10个信号（按日期倒序）")
print(f"{'='*70}")
results.sort(key=lambda x: x['buy_date'], reverse=True)
for r in results[:10]:
    print(f"{r['code']} {r['board']} | 涨停日:{r['limit_date']} | 买入日:{r['buy_date']} | "
          f"MA{r['ma_window']} 贴合{r['price_vs_ma']} | 回调低/涨停低:{r['pullback_low_ratio']} | "
          f"3天收盘:{r['close_3d']:+.1%} | 5天收盘:{r['close_5d']:+.1%}")

# 保存结果
with open('pullback_low_ma_combo_signals.json', 'w', encoding='utf-8') as f:
    json.dump({'stats': {f'MA{k}': dict(v) for k, v in stats.items()}, 'signals': results}, f, ensure_ascii=False, indent=2)
print(f"\n结果已保存: pullback_low_ma_combo_signals.json")
