# -*- coding: utf-8 -*-
"""
30/60分钟MACD底背离回测（从5分钟K线合成）
- 收盘前确认底背离，次日开盘买入
- 持有3天/5天
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from collections import defaultdict, namedtuple
from datetime import datetime, time
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')

ST_CODES = set()
st_path = Path('data/cache/st_codes_tushare.json')
if st_path.exists():
    with open(st_path, 'r', encoding='utf-8') as f:
        ST_CODES = set(json.load(f))

CACHE_DIR = Path('data/cache')

# 简化Bar结构用于合成K线
SynthBar = namedtuple('SynthBar', ['dt', 'open', 'high', 'low', 'close', 'vol', 'amount'])


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def synthesize_klines(min5_bars, period):
    """把5分钟K线合成更高周期（period=6->30分, period=12->60分）"""
    if not min5_bars:
        return []
    daily_groups = defaultdict(list)
    for b in min5_bars:
        daily_groups[b.dt.date()].append(b)

    result = []
    for d, bars in sorted(daily_groups.items()):
        for i in range(0, len(bars), period):
            group = bars[i:i + period]
            if len(group) < period // 2:
                continue
            sb = SynthBar(
                dt=group[-1].dt,
                open=group[0].open,
                high=max(b.high for b in group),
                low=min(b.low for b in group),
                close=group[-1].close,
                vol=sum(b.vol for b in group),
                amount=sum(b.amount for b in group),
            )
            result.append(sb)
    return result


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


def scan_divergence_for_bars(bars, years, label=''):
    """扫描给定bars列表的底背离，bars可以是日线/30分/60分"""
    results = []
    if len(bars) < 80:
        return results

    dates = np.array([b.dt.year for b in bars])
    if not any(np.any(dates == y) for y in years):
        return results

    closes = np.array([b.close for b in bars], dtype=float)
    lows = np.array([b.low for b in bars], dtype=float)
    macd_hist = compute_macd(closes)

    low_idx = find_local_lows(lows, window=2)

    for i in range(len(low_idx) - 1):
        idx1 = low_idx[i]
        idx2 = low_idx[i + 1]

        if idx2 - idx1 < 5:
            continue
        if dates[idx2] not in years:
            continue

        # 价格创新低
        if lows[idx2] >= lows[idx1] * 0.995:
            continue
        # MACD抬高
        if macd_hist[idx2] <= macd_hist[idx1] * 1.01:
            continue
        # MACD为负
        if macd_hist[idx2] >= 0:
            continue

        # 找到下一个交易日的开盘买入价
        buy_price = None
        buy_date = None
        for j in range(idx2 + 1, len(bars)):
            # 检查是否是新的交易日（日期不同）
            d1 = bars[idx2].dt.date() if hasattr(bars[idx2].dt, 'date') else bars[idx2].dt
            d2 = bars[j].dt.date() if hasattr(bars[j].dt, 'date') else bars[j].dt
            if d2 != d1:
                buy_price = bars[j].open
                buy_date = str(d2)
                break

        if buy_price is None or buy_price <= 0:
            continue

        close_3d = None
        close_5d = None
        if idx2 + 1 + 3 < len(bars):
            # 需要跨越到日线才能算3天，这里简化：直接用bars索引（对30/60分不够精确）
            # 更精确的做法：找到3个交易日后的收盘价
            pass

        # 简化为：用合成bars的后续几根来近似（30分: 3天≈24根, 60分: 3天≈12根）
        idx3 = idx2 + 1
        idx5 = idx2 + 1
        # 找到3个交易日后的索引
        start_date = bars[idx2].dt.date() if hasattr(bars[idx2].dt, 'date') else bars[idx2].dt
        for j in range(idx2 + 1, len(bars)):
            d = bars[j].dt.date() if hasattr(bars[j].dt, 'date') else bars[j].dt
            days_diff = (datetime(d.year, d.month, d.day) - datetime(start_date.year, start_date.month, start_date.day)).days
            if days_diff >= 3 and close_3d is None:
                close_3d = bars[j].close / buy_price - 1
            if days_diff >= 5 and close_5d is None:
                close_5d = bars[j].close / buy_price - 1
                break

        results.append({
            'code': '',  # 由调用方填充
            'year': int(dates[idx2]),
            'buy_date': buy_date,
            'period': label,
            'close_3d': close_3d,
            'close_5d': close_5d,
            'low1_price': round(lows[idx1], 2),
            'low2_price': round(lows[idx2], 2),
            'macd1': round(macd_hist[idx1], 4),
            'macd2': round(macd_hist[idx2], 4),
        })

    return results


def scan_all(years, period_name, period_num):
    day_files = list(CACHE_DIR.glob('*_day.pkl.gz'))
    all_signals = []
    print(f"扫描 {years} 年 {period_name} 底背离...")

    # 限制扫描范围以控制时间（先扫前800只主板）
    scan_files = [p for p in day_files if not p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '').startswith(('300', '301', '688', '689'))][:800]
    print(f"  实际扫描: {len(scan_files)} 只主板股票")

    for fi, p in enumerate(scan_files):
        if fi % 200 == 0 and fi > 0:
            print(f"  已扫 {fi} 只，候选 {len(all_signals)} ...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        if code in ST_CODES:
            continue

        # 找对应的min5文件
        min5_path = None
        for prefix in ['sh_', 'sz_']:
            mp = CACHE_DIR / f"{prefix}{code}_min5.pkl.gz"
            if mp.exists():
                min5_path = mp
                break
        if not min5_path:
            continue

        try:
            min5_bars = load_bars(min5_path)
            synth_bars = synthesize_klines(min5_bars, period_num)
        except Exception:
            continue

        signals = scan_divergence_for_bars(synth_bars, years, label=period_name)
        for s in signals:
            s['code'] = code
        all_signals.extend(signals)

    return all_signals


def analyze(signals, name):
    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"共找到 {len(signals)} 个底背离信号")
    if not signals:
        return

    seen = set()
    uniq = []
    for s in signals:
        key = (s['code'], s['buy_date'], s['period'])
        if key not in seen:
            seen.add(key)
            uniq.append(s)
    signals = uniq
    print(f"去重后: {len(signals)} 个")

    c3 = [s['close_3d'] for s in signals if s['close_3d'] is not None]
    c5 = [s['close_5d'] for s in signals if s['close_5d'] is not None]

    def stats(arr, label):
        if not arr:
            return
        arr = np.array(arr)
        win = np.sum(arr > 0) / len(arr)
        print(f"\n{label}:")
        print(f"  信号数: {len(arr)}")
        print(f"  胜率: {win*100:.1f}%")
        print(f"  平均收益: {np.mean(arr)*100:+.2f}%")
        print(f"  中位数: {np.median(arr)*100:+.2f}%")
        print(f"  最大盈利: {np.max(arr)*100:+.2f}%")
        print(f"  最大亏损: {np.min(arr)*100:+.2f}%")

    stats(c3, "持有3天")
    stats(c5, "持有5天")


if __name__ == '__main__':
    # 为了速度，只扫测试集2026年
    s30 = scan_all([2026], '30min', 6)
    analyze(s30, "30分钟底背离 (2026测试集)")

    s60 = scan_all([2026], '60min', 12)
    analyze(s60, "60分钟底背离 (2026测试集)")
