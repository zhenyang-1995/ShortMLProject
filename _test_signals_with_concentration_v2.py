# -*- coding: utf-8 -*-
"""
在历史实盘信号上验证板块集中度过滤效果 —— Baseline + Adaptive MA 双策略对比
"""
import json, glob, gzip, pickle, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, 'src')

# ------------------------------------------------------------------
# 1. 加载映射
# ------------------------------------------------------------------
with open('data/cache/code_to_sector_tushare.json', 'r', encoding='utf-8') as f:
    SECTOR_MAP = json.load(f)
with open('data/cache/st_codes_tushare.json', 'r', encoding='utf-8') as f:
    ST_CODES = set(json.load(f))

print(f"加载行业映射: {len(SECTOR_MAP)} 只, ST股: {len(ST_CODES)} 只\n")

# ------------------------------------------------------------------
# 2. 加载日线数据缓存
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
# 3. 读取 Baseline 信号
# ------------------------------------------------------------------
def load_baseline_signals():
    files = sorted(glob.glob('signals/signal_*.json'))
    signals = []
    for fp in files:
        with open(fp, 'r', encoding='utf-8') as f:
            data = json.load(f)
        sig_date = data.get('date', '')
        for s in data.get('buy_signals', []):
            code = s['code']
            bars = get_day_bars(code)
            if bars is None:
                continue
            signals.append({
                'strategy': 'Baseline',
                'sig_date': sig_date,
                'code': code,
                'name': s.get('name', ''),
                'score': s.get('score', 0),
                'bars': bars,
                'region': code[:3],
                'sector': SECTOR_MAP.get(code, code[:3]),
                'is_st': code in ST_CODES,
            })
    return signals

# ------------------------------------------------------------------
# 4. 读取 Adaptive MA 信号
# ------------------------------------------------------------------
def load_adaptive_ma_signals():
    files = sorted(glob.glob('signals/adaptive_ma_*.json'))
    signals = []
    for fp in files:
        with open(fp, 'r', encoding='utf-8') as f:
            data = json.load(f)
        sig_date = data.get('scan_date', '')
        for s in data.get('signals', []):
            code = s['code']
            bars = get_day_bars(code)
            if bars is None:
                continue
            signals.append({
                'strategy': 'AdaptiveMA',
                'sig_date': sig_date,
                'code': code,
                'name': '',
                'score': s.get('score', 0),
                'bars': bars,
                'region': code[:3],
                'sector': SECTOR_MAP.get(code, code[:3]),
                'is_st': code in ST_CODES,
                'limit_date': s.get('limit_date', ''),
                'ma_window': s.get('ma_window', 0),
            })
    return signals

# ------------------------------------------------------------------
# 5. 计算收益（T+1开盘价买入）
# ------------------------------------------------------------------
def compute_returns(sig):
    bars = sig['bars']
    sig_date = sig['sig_date']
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
    ret_1d = bars[idx + 2].close / buy_price - 1 if idx + 2 < len(bars) else np.nan
    ret_3d = bars[idx + 4].close / buy_price - 1 if idx + 4 < len(bars) else np.nan
    ret_5d = bars[idx + 6].close / buy_price - 1 if idx + 6 < len(bars) else np.nan
    return ret_1d, ret_3d, ret_5d

# ------------------------------------------------------------------
# 6. 核心处理函数
# ------------------------------------------------------------------
def process_signals(signals, strategy_name):
    # 计算收益
    for s in signals:
        r1, r3, r5 = compute_returns(s)
        s['ret_1d'] = r1
        s['ret_3d'] = r3
        s['ret_5d'] = r5

    valid = [s for s in signals if s['ret_3d'] is not None and not np.isnan(s['ret_3d'])]

    # 按日期计算集中度
    date_signals = defaultdict(list)
    for s in valid:
        date_signals[s['sig_date']].append(s)

    for d, sigs in date_signals.items():
        regions = [s['region'] for s in sigs]
        sectors = [s['sector'] for s in sigs]
        rc = Counter(regions)
        sc = Counter(sectors)
        for s in sigs:
            s['same_region_count'] = rc[s['region']]
            s['same_sector_count'] = sc[s['sector']]

    return valid, date_signals

def evaluate(name, signals):
    n = len(signals)
    if n == 0:
        print(f"  [{name:30s}] 无信号")
        return
    wins_1d = sum(1 for s in signals if s['ret_1d'] is not None and s['ret_1d'] >= 0.03)
    wins_3d = sum(1 for s in signals if s['ret_3d'] >= 0.03)
    wins_5d = sum(1 for s in signals if s['ret_5d'] is not None and s['ret_5d'] >= 0.03)
    avg_1d = np.nanmean([s['ret_1d'] for s in signals if s['ret_1d'] is not None])
    avg_3d = np.nanmean([s['ret_3d'] for s in signals])
    avg_5d = np.nanmean([s['ret_5d'] for s in signals if s['ret_5d'] is not None])
    print(f"  [{name:30s}] 信号:{n:3d} 1d胜率:{wins_1d/max(1,n):.1%} 3d胜率:{wins_3d/max(1,n):.1%} "
          f"1d收益:{avg_1d:+.2%} 3d收益:{avg_3d:+.2%} 5d收益:{avg_5d:+.2%}")

# ------------------------------------------------------------------
# 7. 对每种策略运行对比
# ------------------------------------------------------------------
for load_func in [load_baseline_signals, load_adaptive_ma_signals]:
    raw_signals = load_func()
    if not raw_signals:
        continue
    strategy = raw_signals[0]['strategy']
    valid, date_signals = process_signals(raw_signals, strategy)

    print(f"{'='*80}")
    print(f"策略: {strategy} | 原始信号: {len(raw_signals)} | 可计算收益: {len(valid)}")
    print(f"{'='*80}")

    # 基线
    evaluate("全部信号", valid)
    evaluate("排除ST", [s for s in valid if not s['is_st']])

    # 同前缀
    for min_r in [2, 3, 4]:
        evaluate(f"同前缀>={min_r}", [s for s in valid if s['same_region_count'] >= min_r])

    # 同行业
    for min_s in [2, 3, 4]:
        evaluate(f"同行业>={min_s}", [s for s in valid if s['same_sector_count'] >= min_s])

    # 组合
    for min_r, min_s in [(3, 2), (4, 2)]:
        evaluate(f"前缀>={min_r}+行业>={min_s}",
                 [s for s in valid if s['same_region_count'] >= min_r and s['same_sector_count'] >= min_s])

    # OR
    evaluate("前缀>=4 OR 行业>=2",
             [s for s in valid if s['same_region_count'] >= 4 or s['same_sector_count'] >= 2])

    # 每日详情（组合过滤）
    print(f"\n  [{strategy}] 组合: 前缀>=3 + 行业>=2 的每日详情:")
    for d in sorted(date_signals.keys()):
        combo = [s for s in date_signals[d] if s['same_region_count'] >= 3 and s['same_sector_count'] >= 2]
        if combo:
            print(f"    {d}: {len(combo)}只")
            for s in combo:
                print(f"      {s['code']} region={s['region']} sector={s['sector']:<10s} "
                      f"score={s['score']:.3f} 3d={s['ret_3d']:+.2%}")
    print()
