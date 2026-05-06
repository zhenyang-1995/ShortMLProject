# -*- coding: utf-8 -*-
"""
底背离参数优化：扫描不同过滤条件的组合效果
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from collections import defaultdict
from itertools import product
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')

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
    return 2 * (dif - dea)


def find_local_lows(arr, window=2):
    lows = []
    for i in range(window, len(arr) - window):
        if all(arr[i] <= arr[i - j] for j in range(1, window + 1)) and \
           all(arr[i] <= arr[i + j] for j in range(1, window + 1)):
            lows.append(i)
    return lows


def scan_with_params(bars, years, max_pos_60d, min_vol_ratio, require_yang):
    if len(bars) < 80:
        return []

    dates = np.array([b.dt.year for b in bars])
    if not any(np.any(dates == y) for y in years):
        return []

    closes = np.array([b.close for b in bars], dtype=float)
    lows = np.array([b.low for b in bars], dtype=float)
    macd_hist = compute_macd(closes)
    low_idx = find_local_lows(lows, window=2)

    results = []
    for i in range(len(low_idx) - 1):
        idx1 = low_idx[i]
        idx2 = low_idx[i + 1]

        if idx2 - idx1 < 5:
            continue
        if dates[idx2] not in years:
            continue

        if lows[idx2] >= lows[idx1] * 0.995:
            continue
        if macd_hist[idx2] <= macd_hist[idx1] * 1.01:
            continue
        if macd_hist[idx2] >= 0:
            continue

        t_bar = bars[idx2]
        if require_yang and t_bar.close <= t_bar.open:
            continue

        ci = idx2
        window_60 = bars[max(0, ci - 59):ci + 1]
        low_60 = min(b.close for b in window_60)
        high_60 = max(b.close for b in window_60)
        pos_60d = (t_bar.close - low_60) / (high_60 - low_60 + 1e-9)
        if pos_60d > max_pos_60d:
            continue

        recent_vol = np.mean([b.vol for b in bars[max(0, ci - 4):ci + 1]])
        avg_vol = np.mean([b.vol for b in bars[max(0, ci - 19):ci + 1]])
        vol_ratio = recent_vol / avg_vol if avg_vol > 0 else 1.0
        if vol_ratio < min_vol_ratio:
            continue

        # 找T+1开盘买入价
        buy_price = None
        start_date = bars[idx2].dt.date() if hasattr(bars[idx2].dt, 'date') else bars[idx2].dt
        for j in range(idx2 + 1, len(bars)):
            d = bars[j].dt.date() if hasattr(bars[j].dt, 'date') else bars[j].dt
            if d != start_date:
                buy_price = bars[j].open
                break
        if buy_price is None or buy_price <= 0:
            continue

        # 3天收益
        close_3d = None
        for j in range(idx2 + 1, len(bars)):
            d = bars[j].dt.date() if hasattr(bars[j].dt, 'date') else bars[j].dt
            days_diff = (datetime(d.year, d.month, d.day) - datetime(start_date.year, start_date.month, start_date.day)).days
            if days_diff >= 3:
                close_3d = bars[j].close / buy_price - 1
                break

        results.append(close_3d)

    return results


def evaluate_param_set(max_pos_60d, min_vol_ratio, require_yang, years, max_files=800):
    day_files = list(CACHE_DIR.glob('*_day.pkl.gz'))
    scan_files = [p for p in day_files if not p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '').startswith(('300', '301', '688', '689'))][:max_files]

    all_returns = []
    for p in scan_files:
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        if code in ST_CODES:
            continue
        try:
            bars = load_bars(p)
        except Exception:
            continue
        rets = scan_with_params(bars, years, max_pos_60d, min_vol_ratio, require_yang)
        all_returns.extend([r for r in rets if r is not None])

    if not all_returns:
        return 0, 0, 0

    arr = np.array(all_returns)
    win = np.sum(arr > 0) / len(arr)
    return len(arr), win, np.mean(arr), np.median(arr)


if __name__ == '__main__':
    from datetime import datetime

    params = list(product(
        [0.50, 0.60, 0.70],       # max_pos_60d
        [1.0, 1.2, 1.5],          # min_vol_ratio
        [True, False],             # require_yang
    ))

    print(f"扫描 {len(params)} 组参数组合（2026测试集，800只主板）...")
    print(f"{'60日位置':>8} {'放量':>6} {'阳线':>5} {'信号数':>8} {'胜率':>7} {'平均':>8} {'中位数':>8}")
    print("-" * 60)

    best = None
    for max_pos, vol, yang in params:
        n, win, avg, med = evaluate_param_set(max_pos, vol, yang, [2026], max_files=800)
        yang_label = '是' if yang else '否'
        print(f"{max_pos:>8.0%} {vol:>6.1f} {yang_label:>5} {n:>8} {win*100:>6.1f}% {avg*100:>+7.2f}% {med*100:>+7.2f}%")

        if n >= 50 and (best is None or med > best['median']):
            best = {'pos': max_pos, 'vol': vol, 'yang': yang, 'n': n, 'win': win, 'avg': avg, 'median': med}

    if best:
        print(f"\n最佳组合（信号>=50且中位数最高）:")
        print(f"  60日位置<={best['pos']:.0%}, 放量>={best['vol']}, 阳线={best['yang']}")
        print(f"  信号数={best['n']}, 胜率={best['win']*100:.1f}%, 平均={best['avg']*100:+.2f}%, 中位数={best['median']*100:+.2f}%")
