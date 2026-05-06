# -*- coding: utf-8 -*-
"""
日线MACD底背离回测：
- 价格创近期新低，但MACD柱状体抬高
- T+1开盘买入，持有3天/5天
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')

# 加载ST和行业映射
ST_CODES = set()
st_path = Path('data/cache/st_codes_tushare.json')
if st_path.exists():
    with open(st_path, 'r', encoding='utf-8') as f:
        ST_CODES = set(json.load(f))

CACHE_DIR = Path('data/cache')


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def ema(arr, span):
    alpha = 2 / (span + 1)
    out = np.zeros_like(arr, dtype=float)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


def compute_macd(closes):
    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)
    dif = ema12 - ema26
    dea = ema(dif, 9)
    macd_hist = 2 * (dif - dea)
    return dif, dea, macd_hist


def find_local_lows(arr, window=2):
    """找局部低点：左右各window根K线都更高"""
    lows = []
    for i in range(window, len(arr) - window):
        if all(arr[i] <= arr[i - j] for j in range(1, window + 1)) and \
           all(arr[i] <= arr[i + j] for j in range(1, window + 1)):
            lows.append(i)
    return lows


def scan_divergence(years):
    day_files = list(CACHE_DIR.glob('*_day.pkl.gz'))
    results = []
    print(f"扫描 {years} 年日线MACD底背离信号...")

    for fi, p in enumerate(day_files):
        if fi % 1000 == 0 and fi > 0:
            print(f"  已扫 {fi} 只，候选 {len(results)} ...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        if code in ST_CODES:
            continue
        if code.startswith(('300', '301', '688', '689')):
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

        closes = np.array([b.close for b in bars], dtype=float)
        lows = np.array([b.low for b in bars], dtype=float)
        _, _, macd_hist = compute_macd(closes)

        # 找局部低点（前后各2根K线）
        low_idx = find_local_lows(lows, window=2)

        for i in range(len(low_idx) - 1):
            idx1 = low_idx[i]
            idx2 = low_idx[i + 1]

            if idx2 - idx1 < 5:
                continue
            if dates[idx2] not in years:
                continue

            # 价格创新低（允许0.5%误差）
            if lows[idx2] >= lows[idx1] * 0.995:
                continue

            # MACD柱状体抬高（至少高1%）
            if macd_hist[idx2] <= macd_hist[idx1] * 1.01:
                continue

            # MACD柱状体在后低点时为负（零轴下方）
            if macd_hist[idx2] >= 0:
                continue

            buy_idx = idx2 + 1
            if buy_idx >= len(bars):
                continue
            buy_price = bars[buy_idx].open
            if buy_price <= 0:
                continue

            close_3d = bars[buy_idx + 3].close / buy_price - 1 if buy_idx + 3 < len(bars) else np.nan
            close_5d = bars[buy_idx + 5].close / buy_price - 1 if buy_idx + 5 < len(bars) else np.nan

            results.append({
                'code': code,
                'year': int(dates[idx2]),
                'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                'low1_price': round(lows[idx1], 2),
                'low2_price': round(lows[idx2], 2),
                'macd1': round(macd_hist[idx1], 4),
                'macd2': round(macd_hist[idx2], 4),
                'close_3d': close_3d,
                'close_5d': close_5d,
            })

    return results


def analyze(signals):
    print(f"\n共找到 {len(signals)} 个底背离信号")
    if not signals:
        return

    # 去重：同一股票同一日只保留一个
    seen = set()
    uniq = []
    for s in signals:
        key = (s['code'], s['buy_date'])
        if key not in seen:
            seen.add(key)
            uniq.append(s)
    signals = uniq
    print(f"去重后: {len(signals)} 个")

    c3 = [s['close_3d'] for s in signals if not np.isnan(s['close_3d'])]
    c5 = [s['close_5d'] for s in signals if not np.isnan(s['close_5d'])]

    def stats(arr, name):
        if not arr:
            return
        arr = np.array(arr)
        win = np.sum(arr > 0) / len(arr)
        print(f"\n{name}:")
        print(f"  信号数: {len(arr)}")
        print(f"  胜率: {win*100:.1f}%")
        print(f"  平均收益: {np.mean(arr)*100:+.2f}%")
        print(f"  中位数: {np.median(arr)*100:+.2f}%")
        print(f"  最大盈利: {np.max(arr)*100:+.2f}%")
        print(f"  最大亏损: {np.min(arr)*100:+.2f}%")

    stats(c3, "持有3天")
    stats(c5, "持有5天")

    # 按年统计
    by_year = defaultdict(list)
    for s in signals:
        by_year[s['year']].append(s['close_3d'])
    print("\n按年统计(3天收益):")
    for y in sorted(by_year.keys()):
        arr = [v for v in by_year[y] if not np.isnan(v)]
        if arr:
            win = np.sum(np.array(arr) > 0) / len(arr)
            print(f"  {y}: n={len(arr)} 胜率={win*100:.1f}% 平均={np.mean(arr)*100:+.2f}%")


if __name__ == '__main__':
    train = scan_divergence([2024, 2025])
    test = scan_divergence([2026])

    print("\n" + "=" * 60)
    print("训练集 (2024-2025)")
    analyze(train)

    print("\n" + "=" * 60)
    print("测试集 (2026)")
    analyze(test)
