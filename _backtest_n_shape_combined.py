# -*- coding: utf-8 -*-
"""
日线N字反包 + 多策略对比回测：
1. 基线（无条件买入）
2. 基线 + 同前缀>=4
3. 5分钟开盘确认
4. 5分钟开盘确认 + 同前缀>=4
5. 延后30分钟确认（10:00）
6. 延后30分钟确认 + 同前缀>=4
"""
import glob, gzip, pickle, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

sys.path.insert(0, 'src')
cache_dir = Path('data/cache')

MA_WINDOWS = [3, 5, 7, 10, 13]
BREAK_LOW_PCT = 0.02
RECLAIM_PCT = 0.99
DEPTH_MIN = -0.06
DEPTH_MAX = -0.04
MA_RANGE = (0.93, 1.07)
LIMIT_TH = 0.10
CYB_LIMIT_TH = 0.20

def ma_vec(arr, w):
    c = np.cumsum(arr, dtype=float)
    c[w:] = c[w:] - c[:-w]
    out = np.full_like(arr, np.nan)
    out[w-1:] = c[w-1:] / w
    return out

def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)

# ==================================================================
# 1. 扫描日线N字反包信号
# ==================================================================
print("扫描日线N字反包信号...")
day_files = list(cache_dir.glob('*_day.pkl.gz'))
raw_signals = []

for idx, p in enumerate(day_files):
    if idx % 1000 == 0 and idx > 0:
        print(f"  已扫 {idx} 只，信号 {len(raw_signals)}...")

    code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
    if code.startswith(('300', '301', '688', '689')):
        continue

    try:
        bars = load_bars(p)
    except Exception:
        continue
    if len(bars) < 80:
        continue

    dates = np.array([b.dt.year if hasattr(b.dt, 'year') else int(str(b.dt)[:4]) for b in bars])
    if not any(np.any(dates == y) for y in [2026]):
        continue

    recent_amount = np.array([b.amount for b in bars[-20:]])
    if np.mean(recent_amount) < 30_000_000:
        continue

    closes = np.array([b.close for b in bars], dtype=float)
    n = len(bars)
    mas_all = {w: ma_vec(closes, w) for w in [3, 5, 7, 10, 13, 20, 60]}
    prev_closes = np.roll(closes, 1)
    prev_closes[0] = closes[0]
    limit_th = CYB_LIMIT_TH if code.startswith(('300', '301', '688', '689')) else LIMIT_TH

    for li in range(1, n - 12):
        if dates[li] not in [2026]:
            continue

        ret = (closes[li] - prev_closes[li]) / prev_closes[li]
        is_limit = ret >= limit_th and not (code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13)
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

            raw_signals.append({
                'code': code,
                'region': code[:3],
                'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                'buy_idx': buy_idx,
                'bars': bars,
            })
            break

print(f"找到 {len(raw_signals)} 个潜在信号")

# ==================================================================
# 2. 计算同前缀集中度
# ==================================================================
date_signals = defaultdict(list)
for s in raw_signals:
    date_signals[s['buy_date']].append(s)

for d, sigs in date_signals.items():
    rc = Counter([s['region'] for s in sigs])
    for s in sigs:
        s['same_region_count'] = rc[s['region']]

# ==================================================================
# 3. 5分钟数据检查函数
# ==================================================================
def get_min5_for_day(code, buy_date):
    """返回买入日对应的5分钟K线列表、起始索引、全部min5数据"""
    min5_bars = None
    for prefix in ['sh_', 'sz_']:
        mp = cache_dir / f"{prefix}{code}_min5.pkl.gz"
        if mp.exists():
            try:
                with gzip.open(mp, 'rb') as f:
                    min5_bars = pickle.load(f)
            except Exception:
                return None, None, None
            break
    if min5_bars is None:
        return None, None, None

    day_bars = []
    start_idx = None
    for i, b in enumerate(min5_bars):
        d = str(b.dt)
        if d.startswith(buy_date):
            if start_idx is None:
                start_idx = i
            day_bars.append(b)

    if len(day_bars) < 10 or start_idx is None or start_idx < 24:
        return None, None, None

    return day_bars, start_idx, min5_bars


def check_open_confirm(day_bars, start_idx, min5_bars):
    """5分钟开盘确认：开盘后30分钟内出现放量阳线"""
    open_price = day_bars[0].open
    prev24_vol = np.mean([min5_bars[j].vol for j in range(start_idx - 24, start_idx)])

    for i in range(min(6, len(day_bars))):
        b = day_bars[i]
        if b.close <= b.open:
            continue
        if (b.close - b.open) / b.open < 0.005:
            continue
        if b.vol < prev24_vol * 1.5:
            continue
        if b.close < open_price:
            continue
        return True, b.close, str(b.dt)[11:16]

    return False, 0, ""


def check_delayed_confirm(day_bars, start_idx, min5_bars):
    """延后30分钟确认：10:00时价格不崩且翻红"""
    open_price = day_bars[0].open

    # 找到10:00及之前的K线
    bars_before_10 = []
    for b in day_bars:
        t = str(b.dt)[11:16] if len(str(b.dt)) > 16 else ""
        if t <= "10:00":
            bars_before_10.append(b)
        else:
            break

    if len(bars_before_10) < 3:
        return False, 0, ""

    # 条件1：10:00前最低价 >= 开盘价 * 0.98
    min_low = min(b.low for b in bars_before_10)
    if min_low < open_price * 0.98:
        return False, 0, ""

    # 条件2：10:00收盘价 >= 开盘价
    last_bar = bars_before_10[-1]
    if last_bar.close < open_price:
        return False, 0, ""

    # 条件3：10:00时是阳线或平盘
    if last_bar.close < last_bar.open:
        return False, 0, ""

    return True, last_bar.close, str(last_bar.dt)[11:16]


# ==================================================================
# 4. 回测所有组合
# ==================================================================
print("\n回测所有组合...")

# 预计算基线收益和确认状态
for s in raw_signals:
    bars = s['bars']
    buy_idx = s['buy_idx']

    # 基线收益
    if buy_idx < len(bars) and buy_idx + 3 < len(bars):
        s['baseline_ret3'] = bars[buy_idx + 3].close / bars[buy_idx].open - 1
        s['baseline_ret5'] = bars[buy_idx + 5].close / bars[buy_idx].open - 1 if buy_idx + 5 < len(bars) else float('nan')
    else:
        s['baseline_ret3'] = None
        s['baseline_ret5'] = None

    # 5分钟数据
    day_bars, start_idx, min5_all = get_min5_for_day(s['code'], s['buy_date'])
    s['has_min5'] = day_bars is not None

    if day_bars is not None:
        ok1, price1, t1 = check_open_confirm(day_bars, start_idx, min5_all)
        s['open_confirm'] = ok1
        s['open_confirm_price'] = price1
        s['open_confirm_time'] = t1

        ok2, price2, t2 = check_delayed_confirm(day_bars, start_idx, min5_all)
        s['delayed_confirm'] = ok2
        s['delayed_confirm_price'] = price2
        s['delayed_confirm_time'] = t2

        # 确认后收益
        if ok1 and buy_idx + 3 < len(bars):
            s['open_confirm_ret3'] = bars[buy_idx + 3].close / price1 - 1
            s['open_confirm_ret5'] = bars[buy_idx + 5].close / price1 - 1 if buy_idx + 5 < len(bars) else float('nan')
        else:
            s['open_confirm_ret3'] = None

        if ok2 and buy_idx + 3 < len(bars):
            s['delayed_confirm_ret3'] = bars[buy_idx + 3].close / price2 - 1
            s['delayed_confirm_ret5'] = bars[buy_idx + 5].close / price2 - 1 if buy_idx + 5 < len(bars) else float('nan')
        else:
            s['delayed_confirm_ret3'] = None
    else:
        s['open_confirm'] = False
        s['delayed_confirm'] = False

# ==================================================================
# 5. 统计输出
# ==================================================================
print("\n" + "=" * 80)
print("回测结果对比")
print("=" * 80)

def calc(items, ret_key='baseline_ret3', ret5_key='baseline_ret5'):
    n = len(items)
    if n == 0:
        return 0, 0.0, 0.0, 0.0
    wins = sum(1 for x in items if x[ret_key] >= 0.03)
    avg3 = np.mean([x[ret_key] for x in items])
    ret5_vals = [x[ret5_key] for x in items if ret5_key in x and x[ret5_key] == x[ret5_key]]
    avg5 = np.mean(ret5_vals) if ret5_vals else 0.0
    return n, wins / max(1, n), avg3, avg5

def print_row(name, items, ret_key, ret5_key):
    n, wr, r3, r5 = calc(items, ret_key, ret5_key)
    if n == 0:
        print(f"  [{name:30s}] 无信号")
    else:
        print(f"  [{name:30s}] n={n:3d} 胜率={wr:.1%} 3d={r3:+.2%} 5d={r5:+.2%}")

# 基线
print("\n【1. 基线（无条件买入）】")
valid = [s for s in raw_signals if s['baseline_ret3'] is not None]
print_row("全部", valid, 'baseline_ret3', 'baseline_ret5')
print_row("同前缀>=4", [s for s in valid if s['same_region_count'] >= 4], 'baseline_ret3', 'baseline_ret5')
print_row("同前缀>=3", [s for s in valid if s['same_region_count'] >= 3], 'baseline_ret3', 'baseline_ret5')
print_row("同前缀>=2", [s for s in valid if s['same_region_count'] >= 2], 'baseline_ret3', 'baseline_ret5')

# 5分钟开盘确认
print("\n【2. 5分钟开盘确认后买入】")
open_valid = [s for s in raw_signals if s.get('open_confirm_ret3') is not None]
print_row("全部", open_valid, 'open_confirm_ret3', 'open_confirm_ret5')
print_row("同前缀>=4", [s for s in open_valid if s['same_region_count'] >= 4], 'open_confirm_ret3', 'open_confirm_ret5')
print_row("同前缀>=3", [s for s in open_valid if s['same_region_count'] >= 3], 'open_confirm_ret3', 'open_confirm_ret5')
print_row("同前缀>=2", [s for s in open_valid if s['same_region_count'] >= 2], 'open_confirm_ret3', 'open_confirm_ret5')

# 延后30分钟确认
print("\n【3. 延后30分钟确认（10:00）后买入】")
delayed_valid = [s for s in raw_signals if s.get('delayed_confirm_ret3') is not None]
print_row("全部", delayed_valid, 'delayed_confirm_ret3', 'delayed_confirm_ret5')
print_row("同前缀>=4", [s for s in delayed_valid if s['same_region_count'] >= 4], 'delayed_confirm_ret3', 'delayed_confirm_ret5')
print_row("同前缀>=3", [s for s in delayed_valid if s['same_region_count'] >= 3], 'delayed_confirm_ret3', 'delayed_confirm_ret5')
print_row("同前缀>=2", [s for s in delayed_valid if s['same_region_count'] >= 2], 'delayed_confirm_ret3', 'delayed_confirm_ret5')

# 对比：同前缀>=4，三种买入方式的差异
print("\n【4. 同前缀>=4 的三种买入方式对比】")
subset_r4 = [s for s in raw_signals if s['same_region_count'] >= 4 and s['baseline_ret3'] is not None]
print_row("无条件买入", subset_r4, 'baseline_ret3', 'baseline_ret5')
open_r4 = [s for s in subset_r4 if s.get('open_confirm_ret3') is not None]
print_row("5分钟开盘确认", open_r4, 'open_confirm_ret3', 'open_confirm_ret5')
delayed_r4 = [s for s in subset_r4 if s.get('delayed_confirm_ret3') is not None]
print_row("延后30分钟确认", delayed_r4, 'delayed_confirm_ret3', 'delayed_confirm_ret5')

# 溢价分析
if open_valid:
    premium = np.mean([(s['open_confirm_price'] - s['bars'][s['buy_idx']].open) / s['bars'][s['buy_idx']].open
                       for s in open_valid])
    print(f"\n  5分钟开盘确认买入溢价: {premium:+.2%}")

if delayed_valid:
    premium2 = np.mean([(s['delayed_confirm_price'] - s['bars'][s['buy_idx']].open) / s['bars'][s['buy_idx']].open
                        for s in delayed_valid])
    print(f"  延后30分钟确认买入溢价: {premium2:+.2%}")

# 详情：同前缀>=4 + 延后30分钟确认的信号
print("\n【5. 同前缀>=4 + 延后30分钟确认 的信号详情】")
detail = [s for s in raw_signals if s['same_region_count'] >= 4 and s.get('delayed_confirm_ret3') is not None]
for s in sorted(detail, key=lambda x: x['buy_date'], reverse=True):
    print(f"  {s['buy_date']} {s['code']} region={s['region']} "
          f"开盘={s['bars'][s['buy_idx']].open:.2f} 买入={s['delayed_confirm_price']:.2f} "
          f"3d={s['delayed_confirm_ret3']:+.2%}")
