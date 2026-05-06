# -*- coding: utf-8 -*-
"""
选项A：在已有Baseline信号上应用'刚启动'硬过滤
"""
import json, glob, gzip, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, 'src')
cache_dir = Path('data/cache')
DAY_BARS = {}

def get_day_bars(code):
    if code in DAY_BARS:
        return DAY_BARS[code]
    for prefix in ['sh_', 'sz_']:
        p = cache_dir / f"{prefix}{code}_day.pkl.gz"
        if p.exists():
            with gzip.open(p, 'rb') as f:
                DAY_BARS[code] = pickle.load(f)
            return DAY_BARS[code]
    return None

# 读取所有Baseline信号
files = sorted(glob.glob('signals/signal_*.json'))
all_signals = []
for fp in files:
    with open(fp, 'r', encoding='utf-8') as f:
        data = json.load(f)
    sig_date = data.get('date', '')
    for s in data.get('buy_signals', []):
        code = s['code']
        bars = get_day_bars(code)
        if bars is None:
            continue
        # 找信号日索引
        idx = None
        for i, b in enumerate(bars):
            bd = str(b.dt.date() if hasattr(b.dt, 'date') else b.dt)
            if bd == sig_date:
                idx = i
                break
        if idx is None or idx < 60 or idx + 5 >= len(bars):
            continue

        today = bars[idx]
        prev = bars[idx-1]
        ret_1d = (today.close - prev.close) / prev.close
        ret_5d = (today.close - bars[idx-5].close) / bars[idx-5].close
        ret_20d = (today.close - bars[idx-20].close) / bars[idx-20].close
        low_60 = min(b.low for b in bars[max(0, idx-59):idx+1])
        high_60 = max(b.high for b in bars[max(0, idx-59):idx+1])
        pos_60d = (today.close - low_60) / (high_60 - low_60)
        recent_vol = np.mean([b.vol for b in bars[idx-4:idx+1]])
        avg_vol_20 = np.mean([b.vol for b in bars[max(0, idx-19):idx+1]])
        vol_ratio = recent_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0

        limit_th = 0.20 if code.startswith(('300', '688')) else 0.10
        limit_count = 0
        for j in range(max(1, idx-4), idx+1):
            if (bars[j].close - bars[j-1].close) / bars[j-1].close >= limit_th * 0.99:
                limit_count += 1
        consecutive = 0
        for j in range(idx, 0, -1):
            if (bars[j].close - bars[j-1].close) / bars[j-1].close >= limit_th * 0.99:
                consecutive += 1
            else:
                break

        buy_price = bars[idx+1].open
        ret_3d = bars[idx+4].close / buy_price - 1
        ret_5d_out = bars[idx+6].close / buy_price - 1 if idx + 6 < len(bars) else np.nan

        all_signals.append({
            'code': code, 'date': sig_date, 'name': s.get('name', ''),
            'score': s.get('score', 0),
            'ret_1d': ret_1d, 'ret_5d': ret_5d, 'ret_20d': ret_20d,
            'pos_60d': pos_60d, 'vol_ratio': vol_ratio,
            'limit_count': limit_count, 'consecutive': consecutive,
            'ret_3d': ret_3d, 'ret_5d_out': ret_5d_out,
        })

print(f"有效Baseline信号: {len(all_signals)} 条\n")

def stat(name, signals):
    n = len(signals)
    if n == 0:
        print(f"  [{name:20s}] 无信号")
        return
    wins = sum(1 for s in signals if s['ret_3d'] >= 0.03)
    avg3 = np.mean([s['ret_3d'] for s in signals])
    avg5 = np.nanmean([s['ret_5d_out'] for s in signals])
    print(f"  [{name:20s}] n={n:2d} 胜率={wins/max(1,n):.1%} 3d={avg3:+.2%} 5d={avg5:+.2%}")

print("=" * 70)
print("选项A：在已有Baseline信号上应用'刚启动'过滤")
print("=" * 70)
stat("原始全部", all_signals)

# 逐步应用过滤
filters = [
    ("+5日<25%",     lambda s: s['ret_5d'] < 0.25),
    ("+20日<40%",    lambda s: s['ret_20d'] < 0.40),
    ("+60位<0.75",   lambda s: s['pos_60d'] < 0.75),
    ("+连板<2",      lambda s: s['consecutive'] < 2),
    ("+涨停<3",      lambda s: s['limit_count'] < 3),
    ("+1日<10%",     lambda s: s['ret_1d'] < 0.10),
    ("+量比>1.5",    lambda s: s['vol_ratio'] > 1.5),
]

filtered = all_signals[:]
for name, cond in filters:
    filtered = [s for s in filtered if cond(s)]
    stat(name, filtered)

# 按单个条件过滤的效果
print("\n单个条件过滤效果:")
for name, cond in filters:
    subset = [s for s in all_signals if cond(s)]
    stat(name.replace("+", "").strip(), subset)

# 最佳组合
best = [s for s in all_signals if s['ret_5d'] < 0.25 and s['ret_20d'] < 0.40 and s['pos_60d'] < 0.75 and s['consecutive'] < 2]
stat("最佳组合(前4项)", best)

print("\n保留的信号:")
for s in best:
    print(f"  {s['date']} {s['code']} {s['name']:<8s} 1d={s['ret_1d']:+.1%} 5d={s['ret_5d']:+.1%} "
          f"60pos={s['pos_60d']:.2f} 涨停={s['limit_count']} 连板={s['consecutive']} 3d={s['ret_3d']:+.2%}")
