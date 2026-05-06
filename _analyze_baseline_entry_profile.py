# -*- coding: utf-8 -*-
"""
分析 Baseline 信号的"买入位置"画像：
- 信号日的5日/20日涨幅分布
- 是否处于20日高点附近
- 涨停次数
- 这些特征与后续收益的关系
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

# 从日线数据重新计算关键指标（不依赖信号文件中的metrics）
def compute_entry_features(code, bars, sig_date):
    """计算信号日的买入位置特征"""
    idx = None
    for i, b in enumerate(bars):
        bd = str(b.dt.date() if hasattr(b.dt, 'date') else b.dt)
        if bd == sig_date:
            idx = i
            break
    if idx is None or idx < 20:
        return None

    today = bars[idx]
    ret_1d = (today.close - bars[idx-1].close) / bars[idx-1].close
    ret_5d = (today.close - bars[idx-5].close) / bars[idx-5].close
    ret_10d = (today.close - bars[idx-10].close) / bars[idx-10].close
    ret_20d = (today.close - bars[idx-20].close) / bars[idx-20].close
    max_20d = max(b.close for b in bars[idx-19:idx+1])
    near_high = today.close >= max_20d * 0.98
    vol_ratio = np.mean([b.vol for b in bars[idx-4:idx+1]]) / np.mean([b.vol for b in bars[idx-19:idx+1]])

    # 近5日涨停次数
    limit_threshold = 0.20 if code.startswith(('300', '688')) else 0.10
    limit_count = 0
    for i in range(max(1, idx-4), idx+1):
        if (bars[i].close - bars[i-1].close) / bars[i-1].close >= limit_threshold * 0.99:
            limit_count += 1

    # 连板数
    consecutive = 0
    for i in range(idx, 0, -1):
        if (bars[i].close - bars[i-1].close) / bars[i-1].close >= limit_threshold * 0.99:
            consecutive += 1
        else:
            break

    # 距离60日低点/高点的位置
    low_60 = min(b.low for b in bars[max(0, idx-59):idx+1])
    high_60 = max(b.high for b in bars[max(0, idx-59):idx+1])
    pos_in_60d = (today.close - low_60) / (high_60 - low_60) if high_60 > low_60 else 0.5

    # MA偏离
    ma5 = np.mean([b.close for b in bars[idx-4:idx+1]])
    ma10 = np.mean([b.close for b in bars[idx-9:idx+1]])
    ma20 = np.mean([b.close for b in bars[idx-19:idx+1]])
    ma30 = np.mean([b.close for b in bars[max(0, idx-29):idx+1]])
    ma60 = np.mean([b.close for b in bars[max(0, idx-59):idx+1]])

    return {
        'ret_1d': ret_1d,
        'ret_5d': ret_5d,
        'ret_10d': ret_10d,
        'ret_20d': ret_20d,
        'near_high': near_high,
        'vol_ratio': vol_ratio,
        'limit_count': limit_count,
        'consecutive_limit': consecutive,
        'pos_in_60d': pos_in_60d,
        'dist_ma5': (today.close - ma5) / ma5,
        'dist_ma10': (today.close - ma10) / ma10,
        'dist_ma20': (today.close - ma20) / ma20,
        'dist_ma30': (today.close - ma30) / ma30,
        'dist_ma60': (today.close - ma60) / ma60,
    }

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
        feats = compute_entry_features(code, bars, sig_date)
        if feats is None:
            continue
        all_signals.append({
            'sig_date': sig_date,
            'code': code,
            'name': s.get('name', ''),
            'score': s.get('score', 0),
            'ret_3d': r3,
            'ret_5d': r5,
            **feats,
        })

print(f"有效信号: {len(all_signals)} 条\n")

# ------------------------------------------------------------------
# 1. 整体画像
# ------------------------------------------------------------------
print("=" * 70)
print("Baseline 信号买入位置画像")
print("=" * 70)

def pctile(arr, p):
    return np.percentile([x for x in arr if not np.isnan(x)], p)

for label, key in [
    ('1日涨幅', 'ret_1d'),
    ('5日涨幅', 'ret_5d'),
    ('10日涨幅', 'ret_10d'),
    ('20日涨幅', 'ret_20d'),
    ('60日位置(0=低点,1=高点)', 'pos_in_60d'),
    ('距MA5', 'dist_ma5'),
    ('距MA10', 'dist_ma10'),
    ('距MA20', 'dist_ma20'),
    ('距MA30', 'dist_ma30'),
    ('距MA60', 'dist_ma60'),
    ('量比', 'vol_ratio'),
    ('涨停次数', 'limit_count'),
]:
    vals = [s[key] for s in all_signals]
    print(f"{label:<25s} 均值={np.mean(vals):+.2%} 中位数={np.median(vals):+.2%} "
          f"P25={pctile(vals,25):+.2%} P75={pctile(vals,75):+.2%}")

print(f"\n近新高比例: {sum(1 for s in all_signals if s['near_high'])/len(all_signals)*100:.0f}%")
print(f"连板比例:   {sum(1 for s in all_signals if s['consecutive_limit']>=2)/len(all_signals)*100:.0f}%")

# ------------------------------------------------------------------
# 2. 按买入位置分组，看后续收益
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("买入位置 vs 后续收益（核心验证）")
print("=" * 70)

def group_stat(name, signals):
    n = len(signals)
    if n == 0:
        return
    wins = sum(1 for s in signals if s['ret_3d'] >= 0.03)
    print(f"  {name:<30s} n={n:2d} 胜率={wins/max(1,n):.1%} 3d={np.mean([s['ret_3d'] for s in signals]):+.2%}")

# 按5日涨幅分组
print("\n按5日涨幅分组:")
group_stat("5日涨幅<10%",         [s for s in all_signals if s['ret_5d'] < 0.10])
group_stat("5日涨幅10-20%",       [s for s in all_signals if 0.10 <= s['ret_5d'] < 0.20])
group_stat("5日涨幅20-30%",       [s for s in all_signals if 0.20 <= s['ret_5d'] < 0.30])
group_stat("5日涨幅>=30%",        [s for s in all_signals if s['ret_5d'] >= 0.30])

# 按20日涨幅分组
print("\n按20日涨幅分组:")
group_stat("20日涨幅<0% (超跌)",   [s for s in all_signals if s['ret_20d'] < 0])
group_stat("20日涨幅0-20%",       [s for s in all_signals if 0 <= s['ret_20d'] < 0.20])
group_stat("20日涨幅20-50%",      [s for s in all_signals if 0.20 <= s['ret_20d'] < 0.50])
group_stat("20日涨幅>=50%",       [s for s in all_signals if s['ret_20d'] >= 0.50])

# 按60日位置分组
print("\n按60日位置分组:")
group_stat("60日位置<0.3 (低位)",  [s for s in all_signals if s['pos_in_60d'] < 0.3])
group_stat("60日位置0.3-0.7",     [s for s in all_signals if 0.3 <= s['pos_in_60d'] < 0.7])
group_stat("60日位置>=0.7 (高位)", [s for s in all_signals if s['pos_in_60d'] >= 0.7])

# 按是否近新高分组
print("\n按是否近20日新高分组:")
group_stat("非新高", [s for s in all_signals if not s['near_high']])
group_stat("近新高", [s for s in all_signals if s['near_high']])

# 按涨停次数分组
print("\n按近5日涨停次数分组:")
group_stat("涨停0次", [s for s in all_signals if s['limit_count'] == 0])
group_stat("涨停1次", [s for s in all_signals if s['limit_count'] == 1])
group_stat("涨停2次", [s for s in all_signals if s['limit_count'] == 2])
group_stat("涨停>=3次", [s for s in all_signals if s['limit_count'] >= 3])

# 按连板分组
print("\n按连板数分组:")
group_stat("无连板", [s for s in all_signals if s['consecutive_limit'] == 0])
group_stat("1连板",  [s for s in all_signals if s['consecutive_limit'] == 1])
group_stat(">=2连板", [s for s in all_signals if s['consecutive_limit'] >= 2])

# ------------------------------------------------------------------
# 3. 真正的问题：策略选的是"已经涨完了"还是"刚开始涨"？
# ------------------------------------------------------------------
print("\n" + "=" * 70)
print("策略画像总结")
print("=" * 70)

# 计算有多少信号处于"高位"
high_pos = sum(1 for s in all_signals if s['pos_in_60d'] >= 0.7)
high_ret5d = sum(1 for s in all_signals if s['ret_5d'] >= 0.20)
high_ret20d = sum(1 for s in all_signals if s['ret_20d'] >= 0.30)
near_high_count = sum(1 for s in all_signals if s['near_high'])

print(f"\n信号中处于60日高位的比例:     {high_pos/len(all_signals)*100:.0f}%")
print(f"信号中5日涨幅>=20%的比例:      {high_ret5d/len(all_signals)*100:.0f}%")
print(f"信号中20日涨幅>=30%的比例:     {high_ret20d/len(all_signals)*100:.0f}%")
print(f"信号中接近20日新高的比例:      {near_high_count/len(all_signals)*100:.0f}%")

print(f"\n=> 结论: Baseline 策略绝大部分信号买在'已经涨了很多'的位置，")
print(f"   而非'起爆初期'。这不是'底部起爆'策略，而是'高位追涨'策略。")
