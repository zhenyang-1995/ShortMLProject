# -*- coding: utf-8 -*-
"""
深入分析：为什么 Baseline 策略中"同前缀涨停越多"反而收益越差？
"""
import json, glob, gzip, pickle, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, 'src')

# 加载映射
with open('data/cache/code_to_sector_tushare.json', 'r', encoding='utf-8') as f:
    SECTOR_MAP = json.load(f)

cache_dir = Path('data/cache')
DAY_BARS = {}

def get_day_bars(code):
    if code in DAY_BARS:
        return DAY_BARS[code]
    for prefix in ['sh_', 'sz_']:
        p = cache_dir / f"{prefix}{code}_day.pkl.gz"
        if p.exists():
            try:
                with gzip.open(p, 'rb') as f:
                    bars = pickle.load(f)
                DAY_BARS[code] = bars
                return bars
            except Exception:
                pass
    return None

def compute_returns(sig):
    bars = sig['bars']
    idx = None
    for i, b in enumerate(bars):
        bd = str(b.dt.date() if hasattr(b.dt, 'date') else b.dt)
        if bd == sig['sig_date']:
            idx = i
            break
    if idx is None or idx + 1 >= len(bars):
        return None, None
    buy_price = bars[idx + 1].open
    if buy_price <= 0:
        return None, None
    ret_3d = bars[idx + 4].close / buy_price - 1 if idx + 4 < len(bars) else np.nan
    ret_5d = bars[idx + 6].close / buy_price - 1 if idx + 6 < len(bars) else np.nan
    return ret_3d, ret_5d

# 读取所有 Baseline 信号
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
        r3, r5 = compute_returns({'bars': bars, 'sig_date': sig_date})
        if r3 is None or np.isnan(r3):
            continue
        m = s.get('metrics', {}) or {}
        all_signals.append({
            'sig_date': sig_date,
            'code': code,
            'name': s.get('name', ''),
            'score': s.get('score', 0),
            'region': code[:3],
            'sector': SECTOR_MAP.get(code, code[:3]),
            'ret_3d': r3,
            'ret_5d': r5,
            'limit_count': m.get('limit_count', 0) or 0,
            'consecutive_limit': m.get('consecutive_limit', 0) or 0,
            'ret_1d': m.get('ret_1d', 0) or 0,
            'ret_5d_metric': m.get('ret_5d', 0) or 0,
            'vol_ratio': m.get('vol_ratio', 1.0) or 1.0,
            'near_high': bool(m.get('near_high', False)),
            'has_metrics': bool(m and m.get('limit_count') is not None),
        })

# 按日期计算集中度
date_signals = defaultdict(list)
for s in all_signals:
    date_signals[s['sig_date']].append(s)

for d, sigs in date_signals.items():
    rc = Counter([s['region'] for s in sigs])
    sc = Counter([s['sector'] for s in sigs])
    for s in sigs:
        s['same_region_count'] = rc[s['region']]
        s['same_sector_count'] = sc[s['sector']]

concentrated = [s for s in all_signals if s['same_region_count'] >= 4]
scattered = [s for s in all_signals if s['same_region_count'] < 4]

print("=" * 90)
print("Baseline 信号深度分析：为什么‘板块集中’反而差？")
print("=" * 90)

# 分组统计
def stat(name, signals):
    n = len(signals)
    if n == 0:
        print(f"\n[{name}] 无信号")
        return
    wins = sum(1 for s in signals if s['ret_3d'] >= 0.03)
    avg_r3 = np.mean([s['ret_3d'] for s in signals])
    avg_r5 = np.mean([s['ret_5d'] for s in signals if not np.isnan(s['ret_5d'])])
    # 只统计有metrics的信号
    with_metrics = [s for s in signals if s['has_metrics']]
    if with_metrics:
        avg_limit = np.mean([s['limit_count'] for s in with_metrics])
        avg_ret1d = np.mean([s['ret_1d'] for s in with_metrics])
        avg_ret5d = np.mean([s['ret_5d_metric'] for s in with_metrics])
        avg_vol = np.mean([s['vol_ratio'] for s in with_metrics])
        near_high_pct = sum(1 for s in with_metrics if s['near_high']) / len(with_metrics) * 100
        avg_consecutive = np.mean([s['consecutive_limit'] for s in with_metrics])
        metric_note = f" (有metrics={len(with_metrics)}只)"
    else:
        avg_limit = avg_ret1d = avg_ret5d = avg_vol = near_high_pct = avg_consecutive = 0
        metric_note = " (无metrics)"

    print(f"\n[{name}] 信号:{n} 胜率:{wins/n:.1%} 3d:{avg_r3:+.2%} 5d:{avg_r5:+.2%}{metric_note}")
    if with_metrics:
        print(f"  涨停次数={avg_limit:.2f} 1日涨幅={avg_ret1d:+.1%} 5日涨幅={avg_ret5d:+.1%} "
              f"量比={avg_vol:.2f} 近新高={near_high_pct:.0f}% 连板={avg_consecutive:.2f}")

stat("全部信号", all_signals)
stat("同前缀>=4 (板块集中)", concentrated)
stat("同前缀<4 (分散)", scattered)

# 逐只列出板块集中的信号
print("\n" + "=" * 90)
print("板块集中信号 (同前缀>=4) 逐只详情")
print("=" * 90)
for d in sorted(date_signals.keys()):
    sigs = [s for s in date_signals[d] if s['same_region_count'] >= 4]
    if not sigs:
        continue
    print(f"\n{d}: {len(sigs)}只")
    for s in sigs:
        print(f"  {s['code']} {s['name']:<8s} 3d={s['ret_3d']:+.2%} "
              f"涨停={s['limit_count']}次 连板={s['consecutive_limit']} "
              f"1日={s['ret_1d']:+.1%} 5日={s['ret_5d_metric']:+.1%} "
              f"新高={'Y' if s['near_high'] else 'N'} 量={s['vol_ratio']:.1f}x")

# 分散信号中收益最好的
print("\n" + "=" * 90)
print("分散信号 (同前缀<4) 收益Top 5")
print("=" * 90)
scattered_sorted = sorted(scattered, key=lambda x: x['ret_3d'], reverse=True)
for s in scattered_sorted[:5]:
    print(f"  {s['code']} {s['name']:<8s} 3d={s['ret_3d']:+.2%} "
          f"涨停={s['limit_count']}次 1日={s['ret_1d']:+.1%} 5日={s['ret_5d_metric']:+.1%} "
          f"新高={'Y' if s['near_high'] else 'N'}")

# 关键对比
print("\n" + "=" * 90)
print("关键指标对比（仅统计有metrics的信号）")
print("=" * 90)

c_with = [s for s in concentrated if s['has_metrics']]
s_with = [s for s in scattered if s['has_metrics']]

if c_with and s_with:
    print(f"\n指标              | 板块集中 (n={len(c_with)}) | 分散 (n={len(s_with)})")
    print("-" * 60)
    for label, key in [
        ('涨停次数', 'limit_count'),
        ('1日涨幅', 'ret_1d'),
        ('5日涨幅', 'ret_5d_metric'),
        ('量比', 'vol_ratio'),
        ('连板数', 'consecutive_limit'),
    ]:
        cv = np.mean([s[key] for s in c_with])
        sv = np.mean([s[key] for s in s_with])
        if key in ['ret_1d', 'ret_5d_metric']:
            print(f"{label:<16s} | {cv:+.2%}           | {sv:+.2%}")
        else:
            print(f"{label:<16s} | {cv:.2f}            | {sv:.2f}")
    print(f"{'近新高比例':<16s} | {sum(1 for s in c_with if s['near_high'])/len(c_with)*100:.0f}%           | {sum(1 for s in s_with if s['near_high'])/len(s_with)*100:.0f}%")

# 最终结论
print("\n" + "=" * 90)
print("结论")
print("=" * 90)
print(f"""
1. 板块集中的信号 (同前缀>=4) 3天收益: {np.mean([s['ret_3d'] for s in concentrated]):+.2%}
2. 分散信号 (同前缀<4) 3天收益:        {np.mean([s['ret_3d'] for s in scattered]):+.2%}

核心原因:
- Baseline 是追涨型策略，买入前股票已经大涨（5日涨幅通常>15%）
- 当同板块>=4只同时入选时，说明板块已全面高潮、情绪一致
- 此时买入 = 在短期高点接盘，次日获利盘涌出导致回调
- 分散信号往往是"独狼"强势股，不受板块整体退潮影响，反而能延续上涨

这与 N字反包策略完全相反:
- N字反包买入的是"洗盘后"，同板块集中 = 资金共识 = 继续拉升
- Baseline 买入的是"高潮时"，同板块集中 = 情绪顶点 = 接盘
""")
