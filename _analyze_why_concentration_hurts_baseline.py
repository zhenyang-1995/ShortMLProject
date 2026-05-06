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

# 读取所有 Baseline 信号（带完整 metrics）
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
        all_signals.append({
            'sig_date': sig_date,
            'code': code,
            'name': s.get('name', ''),
            'score': s.get('score', 0),
            'region': code[:3],
            'sector': SECTOR_MAP.get(code, code[:3]),
            'ret_3d': r3,
            'ret_5d': r5,
            'metrics': s.get('metrics', {}),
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

# 分组对比
print("=" * 90)
print("Baseline 信号深度分析：为什么‘板块集中’反而差？")
print("=" * 90)

def analyze_group(name, signals):
    n = len(signals)
    if n == 0:
        print(f"\n[{name}] 无信号")
        return

    avg_r3 = np.mean([s['ret_3d'] for s in signals])
    avg_r5 = np.mean([s['ret_5d'] for s in signals if not np.isnan(s['ret_5d'])])
    wins = sum(1 for s in signals if s['ret_3d'] >= 0.03)

    # 关键指标
    avg_limit_count = np.mean([s['metrics'].get('limit_count', 0) for s in signals])
    avg_ret5d = np.mean([s['metrics'].get('ret_5d', 0) for s in signals])
    avg_ret1d = np.mean([s['metrics'].get('ret_1d', 0) for s in signals])
    avg_vol_ratio = np.mean([s['metrics'].get('vol_ratio', 1.0) for s in signals])
    near_high_pct = sum(1 for s in signals if s['metrics'].get('near_high')) / n * 100
    consecutive_avg = np.mean([s['metrics'].get('consecutive_limit', 0) for s in signals])
    avg_score = np.mean([s['score'] for s in signals])

    print(f"\n[{name}] 信号:{n} 胜率:{wins/n:.1%} 3d:{avg_r3:+.2%} 5d:{avg_r5:+.2%}")
    print(f"  特征: 涨停次数={avg_limit_count:.2f} 5日涨幅={avg_ret5d:+.1%} 1日涨幅={avg_ret1d:+.1%} "
          f"量比={avg_vol_ratio:.2f} 近新高={near_high_pct:.0f}% 连板={consecutive_avg:.2f} 模型分={avg_score:.3f}")

# 核心对比：全部 vs 同前缀>=4 vs 同前缀<4
analyze_group("全部信号", all_signals)
analyze_group("同前缀>=4 (板块集中)", [s for s in all_signals if s['same_region_count'] >= 4])
analyze_group("同前缀<4 (分散)", [s for s in all_signals if s['same_region_count'] < 4])
analyze_group("同行业>=2", [s for s in all_signals if s['same_sector_count'] >= 2])
analyze_group("同行业<2", [s for s in all_signals if s['same_sector_count'] < 2])

# 逐只列出同前缀>=4的信号详情
print("\n" + "=" * 90)
print("同前缀>=4 的信号逐只详情")
print("=" * 90)
for d in sorted(date_signals.keys()):
    sigs = [s for s in date_signals[d] if s['same_region_count'] >= 4]
    if not sigs:
        continue
    print(f"\n{d}: {len(sigs)}只")
    for s in sigs:
        m = s['metrics']
        print(f"  {s['code']} {s['name']:<8s} 3d={s['ret_3d']:+.2%} "
              f"涨停={m.get('limit_count',0)}次 连板={m.get('consecutive_limit',0)} "
              f"5日={m.get('ret_5d',0):+.1%} 1日={m.get('ret_1d',0):+.1%} "
              f"新高={'Y' if m.get('near_high') else 'N'} 量={m.get('vol_ratio',0):.1f}x")

# 逐只列出被过滤掉的（分散）信号中收益最好的几只
print("\n" + "=" * 90)
print("同前缀<4 (分散信号) 中收益Top 5")
print("=" * 90)
scattered = [s for s in all_signals if s['same_region_count'] < 4]
scattered.sort(key=lambda x: x['ret_3d'], reverse=True)
for s in scattered[:5]:
    m = s['metrics']
    print(f"  {s['code']} {s['name']:<8s} 3d={s['ret_3d']:+.2%} "
          f"涨停={m.get('limit_count',0)}次 5日={m.get('ret_5d',0):+.1%} "
          f"1日={m.get('ret_1d',0):+.1%} 新高={'Y' if m.get('near_high') else 'N'}")

# 核心洞察：分析"同前缀>=4"的信号是否在 signal 日已经涨幅过大
print("\n" + "=" * 90)
print("核心假设验证：板块集中的信号是否在买入前已经‘涨太多’？")
print("=" * 90)

# 计算买入前1日涨幅的分布
concentrated = [s for s in all_signals if s['same_region_count'] >= 4]
scattered = [s for s in all_signals if s['same_region_count'] < 4]

print(f"\n买入前1日涨幅分布:")
print(f"  板块集中 (n={len(concentrated)}): 均值={np.mean([s['metrics'].get('ret_1d',0) for s in concentrated]):+.2%} "
      f"中位数={np.median([s['metrics'].get('ret_1d',0) for s in concentrated]):+.2%}")
print(f"  分散信号 (n={len(scattered)}):   均值={np.mean([s['metrics'].get('ret_1d',0) for s in scattered]):+.2%} "
      f"中位数={np.median([s['metrics'].get('ret_1d',0) for s in scattered]):+.2%}")

print(f"\n5日涨幅分布:")
print(f"  板块集中: 均值={np.mean([s['metrics'].get('ret_5d',0) for s in concentrated]):+.2%} "
      f"中位数={np.median([s['metrics'].get('ret_5d',0) for s in concentrated]):+.2%}")
print(f"  分散信号: 均值={np.mean([s['metrics'].get('ret_5d',0) for s in scattered]):+.2%} "
      f"中位数={np.median([s['metrics'].get('ret_5d',0) for s in scattered]):+.2%}")

print(f"\n涨停次数分布:")
print(f"  板块集中: 均值={np.mean([s['metrics'].get('limit_count',0) for s in concentrated]):.2f}")
print(f"  分散信号: 均值={np.mean([s['metrics'].get('limit_count',0) for s in scattered]):.2f}")
