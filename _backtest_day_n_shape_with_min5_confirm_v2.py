# -*- coding: utf-8 -*-
"""
日线N字反包 + 5分钟开盘确认 回测（简化版）
"""
import glob, gzip, pickle, sys
from pathlib import Path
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

# 1. 扫描日线N字反包
print("扫描日线N字反包信号...")
day_files = list(cache_dir.glob('*_day.pkl.gz'))
signals = []

for idx, p in enumerate(day_files):
    if idx % 1000 == 0 and idx > 0:
        print(f"  已扫 {idx} 只，信号 {len(signals)}...")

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

            signals.append({
                'code': code,
                'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                'buy_idx': buy_idx,
                'bars': bars,
            })
            break

print(f"找到 {len(signals)} 个潜在信号")

# 2. 5分钟确认检查
print("\n检查5分钟开盘确认...")
baseline = []
confirmed = []
unconfirmed = []

for s in signals:
    bars = s['bars']
    buy_idx = s['buy_idx']
    code = s['code']
    buy_date = s['buy_date']

    # 基线收益
    if buy_idx < len(bars) and buy_idx + 3 < len(bars):
        buy_price = bars[buy_idx].open
        ret3 = bars[buy_idx + 3].close / buy_price - 1
        ret5 = bars[buy_idx + 5].close / buy_price - 1 if buy_idx + 5 < len(bars) else float('nan')
        baseline.append({'ret_3d': ret3, 'ret_5d': ret5, 'code': code, 'date': buy_date})

    # 5分钟确认
    min5_bars = None
    for prefix in ['sh_', 'sz_']:
        mp = cache_dir / f"{prefix}{code}_min5.pkl.gz"
        if mp.exists():
            try:
                with gzip.open(mp, 'rb') as f:
                    min5_bars = pickle.load(f)
            except Exception:
                pass
            break

    if min5_bars is None or len(min5_bars) < 50:
        unconfirmed.append({'ret_3d': ret3, 'code': code, 'date': buy_date})
        continue

    # 找到买入日对应的5分钟K线
    day_bars = []
    start_idx = None
    for i, b in enumerate(min5_bars):
        d = str(b.dt)
        if d.startswith(buy_date):
            if start_idx is None:
                start_idx = i
            day_bars.append(b)

    if len(day_bars) < 6 or start_idx is None or start_idx < 24:
        unconfirmed.append({'ret_3d': ret3, 'code': code, 'date': buy_date})
        continue

    open_price = day_bars[0].open
    prev24_vol = np.mean([min5_bars[j].vol for j in range(start_idx - 24, start_idx)])

    # 检查开盘后30分钟内是否有确认
    found = False
    confirm_price = 0
    confirm_time = ""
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
        found = True
        confirm_price = b.close
        confirm_time = str(b.dt)[11:16] if len(str(b.dt)) > 16 else ""
        break

    if found and confirm_price > 0 and buy_idx + 3 < len(bars):
        ret3_c = bars[buy_idx + 3].close / confirm_price - 1
        ret5_c = bars[buy_idx + 5].close / confirm_price - 1 if buy_idx + 5 < len(bars) else float('nan')
        confirmed.append({
            'ret_3d': ret3_c, 'ret_5d': ret5_c,
            'code': code, 'date': buy_date, 'time': confirm_time,
            'buy_price': confirm_price, 'open_price': open_price
        })
    else:
        unconfirmed.append({'ret_3d': ret3, 'code': code, 'date': buy_date})

print(f"基线: {len(baseline)}  确认: {len(confirmed)}  未确认: {len(unconfirmed)}")

# 3. 统计
print("\n" + "=" * 70)
print("回测结果")
print("=" * 70)

def stat(name, items):
    n = len(items)
    if n == 0:
        print(f"  [{name:20s}] 无信号")
        return
    wins = sum(1 for x in items if x['ret_3d'] >= 0.03)
    avg3 = np.mean([x['ret_3d'] for x in items])
    ret5_vals = [x['ret_5d'] for x in items if 'ret_5d' in x and not (x['ret_5d'] != x['ret_5d'])]  # not nan
    avg5 = np.mean(ret5_vals) if ret5_vals else float('nan')
    print(f"  [{name:20s}] n={n:3d} 胜率={wins/max(1,n):.1%} 3d={avg3:+.2%} 5d={avg5:+.2%}")

stat("基线(无条件买入)", baseline)
stat("5分钟确认后买入", confirmed)
stat("未确认的信号", unconfirmed)

if confirmed:
    price_premium = np.mean([(c['buy_price'] - c['open_price']) / c['open_price'] for c in confirmed])
    print(f"\n  确认买入价相对开盘价溢价: {price_premium:+.2%}")

    # 时间分布
    time_buckets = {}
    for c in confirmed:
        t = c.get('time', '')
        bucket = t[:2] + ':00' if len(t) >= 2 else 'unknown'
        if bucket not in time_buckets:
            time_buckets[bucket] = []
        time_buckets[bucket].append(c)

    print(f"\n  确认时间分布:")
    for t, items in sorted(time_buckets.items()):
        wins_t = sum(1 for x in items if x['ret_3d'] >= 0.03)
        avg_t = np.mean([x['ret_3d'] for x in items])
        print(f"    {t}: {len(items)}只 胜率={wins_t/len(items):.1%} 3d={avg_t:+.2%}")

    print(f"\n  最近10条确认信号:")
    recent = sorted(confirmed, key=lambda x: x['date'], reverse=True)[:10]
    for c in recent:
        print(f"    {c['date']} {c['code']} 时间={c.get('time','')} "
              f"开盘={c['open_price']:.2f} 买入={c['buy_price']:.2f} "
              f"3d={c['ret_3d']:+.2%}")
