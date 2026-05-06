# -*- coding: utf-8 -*-
"""
在历史实盘信号上验证板块集中度过滤效果。
读取 signals/signal_*.json，计算T+1买入后的3天/5天收益，分组对比。
"""
import json, glob, gzip, pickle, sys
from pathlib import Path
from collections import Counter
from datetime import datetime, date
import numpy as np

sys.path.insert(0, 'src')
from data.tdx_parser import Bar

# ------------------------------------------------------------------
# 1. 加载映射
# ------------------------------------------------------------------
with open('data/cache/code_to_sector_tushare.json', 'r', encoding='utf-8') as f:
    SECTOR_MAP = json.load(f)
with open('data/cache/st_codes_tushare.json', 'r', encoding='utf-8') as f:
    ST_CODES = set(json.load(f))

print(f"加载行业映射: {len(SECTOR_MAP)} 只, ST股: {len(ST_CODES)} 只")

# ------------------------------------------------------------------
# 2. 加载日线数据缓存（按需）
# ------------------------------------------------------------------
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

# ------------------------------------------------------------------
# 3. 读取所有历史信号
# ------------------------------------------------------------------
signal_files = sorted(glob.glob('signals/signal_*.json'))
print(f"信号文件: {len(signal_files)} 个")

all_signals = []  # 每条: {date, code, name, close_price, score, bars}
for fp in signal_files:
    with open(fp, 'r', encoding='utf-8') as f:
        data = json.load(f)
    sig_date = data.get('date', '')
    for s in data.get('buy_signals', []):
        code = s['code']
        bars = get_day_bars(code)
        if bars is None:
            continue
        all_signals.append({
            'sig_date': sig_date,
            'code': code,
            'name': s.get('name', ''),
            'score': s.get('score', 0),
            'close_price': s.get('close_price', 0),
            'bars': bars,
            'region': code[:3],
            'sector': SECTOR_MAP.get(code, code[:3]),
            'is_st': code in ST_CODES,
        })

print(f"总买入信号: {len(all_signals)} 条")

# ------------------------------------------------------------------
# 4. 计算收益
# ------------------------------------------------------------------
def compute_returns(sig):
    bars = sig['bars']
    sig_date = sig['sig_date']
    # 找到信号日索引
    idx = None
    for i, b in enumerate(bars):
        bd = str(b.dt.date() if hasattr(b.dt, 'date') else b.dt)
        if bd == sig_date:
            idx = i
            break
    if idx is None or idx + 1 >= len(bars):
        return None, None, None
    buy_price = bars[idx + 1].open
    if buy_price <= 0:
        return None, None, None
    ret_3d = bars[idx + 4].close / buy_price - 1 if idx + 4 < len(bars) else np.nan
    ret_5d = bars[idx + 6].close / buy_price - 1 if idx + 6 < len(bars) else np.nan
    ret_1d = bars[idx + 2].close / buy_price - 1 if idx + 2 < len(bars) else np.nan
    return ret_1d, ret_3d, ret_5d

for s in all_signals:
    r1, r3, r5 = compute_returns(s)
    s['ret_1d'] = r1
    s['ret_3d'] = r3
    s['ret_5d'] = r5

# 过滤掉无法计算收益的
valid_signals = [s for s in all_signals if s['ret_3d'] is not None and not np.isnan(s['ret_3d'])]
print(f"可计算3天收益: {len(valid_signals)} 条")

# ------------------------------------------------------------------
# 5. 按日期计算集中度
# ------------------------------------------------------------------
from collections import defaultdict

date_signals = defaultdict(list)
for s in valid_signals:
    date_signals[s['sig_date']].append(s)

# 给每条信号标注同日集中度
for d, signals in date_signals.items():
    regions = [s['region'] for s in signals]
    sectors = [s['sector'] for s in signals]
    region_counter = Counter(regions)
    sector_counter = Counter(sectors)
    for s in signals:
        s['same_region_count'] = region_counter[s['region']]
        s['same_sector_count'] = sector_counter[s['sector']]

# ------------------------------------------------------------------
# 6. 分组统计
# ------------------------------------------------------------------
def evaluate(name, signals):
    n = len(signals)
    if n == 0:
        print(f"[{name:25s}] 无信号")
        return
    wins_1d = sum(1 for s in signals if s['ret_1d'] is not None and s['ret_1d'] >= 0.03)
    wins_3d = sum(1 for s in signals if s['ret_3d'] >= 0.03)
    wins_5d = sum(1 for s in signals if s['ret_5d'] is not None and s['ret_5d'] >= 0.03)
    avg_1d = np.nanmean([s['ret_1d'] for s in signals if s['ret_1d'] is not None])
    avg_3d = np.nanmean([s['ret_3d'] for s in signals])
    avg_5d = np.nanmean([s['ret_5d'] for s in signals if s['ret_5d'] is not None])
    print(f"[{name:25s}] 信号:{n:3d} 1d胜率:{wins_1d/max(1,n):.1%} 3d胜率:{wins_3d/max(1,n):.1%} "
          f"1d收益:{avg_1d:+.2%} 3d收益:{avg_3d:+.2%} 5d收益:{avg_5d:+.2%}")

print(f"\n{'='*80}")
print("历史实盘信号 — 板块集中度过滤效果对比")
print(f"{'='*80}")

# 基线
evaluate("全部信号", valid_signals)

# 排除ST
non_st = [s for s in valid_signals if not s['is_st']]
evaluate("排除ST", non_st)

# 同前缀
for min_r in [2, 3, 4]:
    filtered = [s for s in valid_signals if s['same_region_count'] >= min_r]
    evaluate(f"同前缀>={min_r}", filtered)

# 同行业
for min_s in [2, 3, 4]:
    filtered = [s for s in valid_signals if s['same_sector_count'] >= min_s]
    evaluate(f"同行业>={min_s}", filtered)

# 组合
for min_r, min_s in [(3, 2), (4, 2)]:
    filtered = [s for s in valid_signals if s['same_region_count'] >= min_r and s['same_sector_count'] >= min_s]
    evaluate(f"前缀>={min_r}+行业>={min_s}", filtered)

# OR 组合
filtered_or = [s for s in valid_signals if s['same_region_count'] >= 4 or s['same_sector_count'] >= 2]
evaluate("前缀>=4 OR 行业>=2", filtered_or)

# ------------------------------------------------------------------
# 7. 按日期详情（仅组合过滤）
# ------------------------------------------------------------------
print(f"\n{'='*80}")
print("组合过滤: 同前缀>=3 + 同行业>=2 的每日信号详情")
print(f"{'='*80}")
for d in sorted(date_signals.keys()):
    signals = date_signals[d]
    combo = [s for s in signals if s['same_region_count'] >= 3 and s['same_sector_count'] >= 2]
    if combo:
        print(f"\n{d}: {len(combo)}只")
        for s in combo:
            print(f"  {s['code']} {s['name']:<8s} region={s['region']} sector={s['sector']:<10s} "
                  f"score={s['score']:.3f} 3d={s['ret_3d']:+.2%}")

# ------------------------------------------------------------------
# 8. 同前缀>=4 的每日详情
# ------------------------------------------------------------------
print(f"\n{'='*80}")
print("同前缀>=4 的每日信号详情")
print(f"{'='*80}")
for d in sorted(date_signals.keys()):
    signals = date_signals[d]
    r4 = [s for s in signals if s['same_region_count'] >= 4]
    if r4:
        print(f"\n{d}: {len(r4)}只")
        for s in r4:
            print(f"  {s['code']} {s['name']:<8s} region={s['region']} sector={s['sector']:<10s} "
                  f"score={s['score']:.3f} 3d={s['ret_3d']:+.2%}")
