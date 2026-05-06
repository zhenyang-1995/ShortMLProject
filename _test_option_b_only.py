# -*- coding: utf-8 -*-
"""
选项B：基于5分钟K线的超短起爆策略
只扫描500只有min5数据的股票，确保60秒内完成
"""
import glob, gzip, pickle, sys, random
from pathlib import Path
import numpy as np

sys.path.insert(0, 'src')
cache_dir = Path('data/cache')
random.seed(42)

# 获取所有有min5数据的股票代码，随机选500只
min5_files = glob.glob(str(cache_dir / '*_min5.pkl.gz'))
all_codes = []
for p in min5_files:
    stem = Path(p).stem.replace('_min5', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
    if not stem.startswith(('300', '301', '688', '689')):
        all_codes.append(stem)

# 优先选有day数据且流动性好的，随机选500只
selected = random.sample(all_codes, min(500, len(all_codes)))
print(f"总min5股票: {len(all_codes)}，本次扫描: {len(selected)} 只")

results = []

for idx, code in enumerate(selected):
    if idx % 100 == 0 and idx > 0:
        print(f"  已扫 {idx}/{len(selected)}，信号 {len(results)}...")

    # 加载日线
    day_bars = None
    for prefix in ['sh_', 'sz_']:
        dp = cache_dir / f"{prefix}{code}_day.pkl.gz"
        if dp.exists():
            with gzip.open(dp, 'rb') as f:
                day_bars = pickle.load(f)
            break
    if day_bars is None or len(day_bars) < 80:
        continue

    # 加载5分钟
    min5_bars = None
    for prefix in ['sh_', 'sz_']:
        mp = cache_dir / f"{prefix}{code}_min5.pkl.gz"
        if mp.exists():
            with gzip.open(mp, 'rb') as f:
                min5_bars = pickle.load(f)
            break
    if min5_bars is None or len(min5_bars) < 200:
        continue

    # 流动性过滤
    if np.mean([b.amount for b in day_bars[-20:]]) < 30_000_000:
        continue

    # 日线转数组
    n_day = len(day_bars)
    d_c = np.array([b.close for b in day_bars])
    d_o = np.array([b.open for b in day_bars])
    d_h = np.array([b.high for b in day_bars])
    d_l = np.array([b.low for b in day_bars])
    d_dates = [str(b.dt.date() if hasattr(b.dt, 'date') else b.dt) for b in day_bars]
    day_index = {d: i for i, d in enumerate(d_dates)}

    # 5分钟转数组
    n_min5 = len(min5_bars)
    m_c = np.array([b.close for b in min5_bars])
    m_h = np.array([b.high for b in min5_bars])
    m_v = np.array([b.vol for b in min5_bars])
    m_dates = [str(b.dt) for b in min5_bars]

    # 向量化计算24根滚动最高价和平均成交量
    roll24_high = np.empty(n_min5)
    roll24_vol = np.empty(n_min5)
    for i in range(n_min5):
        start = max(0, i - 24)
        roll24_high[i] = np.max(m_h[start:i]) if i > 0 else m_h[0]
        roll24_vol[i] = np.mean(m_v[start:i]) if i > 0 else m_v[0]

    # 向量化MA12
    ma12 = np.empty(n_min5)
    for i in range(n_min5):
        ma12[i] = np.mean(m_c[max(0, i-11):i+1])

    # 时间过滤
    valid_time = np.array([len(d) > 16 and "10:00" <= d[11:16] <= "14:30" for d in m_dates])

    # 批量计算日线指标（60日后）
    d_ret5 = np.empty(n_day)
    d_pos60 = np.empty(n_day)
    for i in range(60, n_day):
        d_ret5[i] = (d_c[i] - d_c[max(0, i-5)]) / d_c[max(0, i-5)] if i >= 5 else 0
        low60 = np.min(d_l[max(0, i-59):i+1])
        high60 = np.max(d_h[max(0, i-59):i+1])
        d_pos60[i] = (d_c[i] - low60) / (high60 - low60) if high60 > low60 else 0.5

    # 扫描起爆点
    for i in range(48, n_min5 - 1):
        if not valid_time[i]:
            continue
        day_str = m_dates[i][:10]
        if day_str not in day_index:
            continue
        di = day_index[day_str]
        if di < 60 or di >= n_day - 5:
            continue

        # 日线过滤
        if d_ret5[di] >= 0.20 or d_pos60[di] >= 0.75:
            continue

        # 5分钟突破
        if roll24_vol[i] <= 0 or m_v[i] < roll24_vol[i] * 2.0:
            continue
        if m_c[i] <= roll24_high[i] * 1.005:
            continue
        if m_c[i] < ma12[i]:
            continue

        # 当日涨幅不能太大
        if di > 0:
            day_ret = (d_c[di] - d_c[di-1]) / d_c[di-1]
            if day_ret >= 0.07:
                continue

        buy_price = d_o[di+1]
        if buy_price <= 0:
            continue
        ret3 = d_c[di+4] / buy_price - 1 if di + 4 < n_day else np.nan
        ret5 = d_c[di+6] / buy_price - 1 if di + 6 < n_day else np.nan
        if np.isnan(ret3):
            continue

        results.append({
            'code': code, 'date': day_str, 'time': m_dates[i][11:16],
            'day_ret': day_ret if di > 0 else 0,
            'ret_5d': d_ret5[di], 'pos_60d': d_pos60[di],
            'breakout_pct': (m_c[i] - roll24_high[i]) / roll24_high[i],
            'vol_ratio': m_v[i] / roll24_vol[i],
            'ret_3d': ret3, 'ret_5d_out': ret5,
        })

print(f"\n扫描完成: {len(results)} 个5分钟起爆信号（2026年，500只股票）")

if len(results) >= 5:
    wins = sum(1 for r in results if r['ret_3d'] >= 0.03)
    avg3 = np.mean([r['ret_3d'] for r in results])
    avg5 = np.nanmean([r['ret_5d_out'] for r in results])
    print(f"[全部] n={len(results)} 胜率={wins/len(results):.1%} 3d={avg3:+.2%} 5d={avg5:+.2%}")

    for name, cond in [
        ("10-11点", lambda r: "10:00" <= r['time'] < "11:00"),
        ("11-11:30", lambda r: "11:00" <= r['time'] < "11:30"),
        ("13-14点", lambda r: "13:00" <= r['time'] < "14:00"),
        ("14-14:30", lambda r: "14:00" <= r['time'] <= "14:30"),
        ("突破<1%", lambda r: r['breakout_pct'] < 0.01),
        ("突破1-3%", lambda r: 0.01 <= r['breakout_pct'] < 0.03),
        ("突破>=3%", lambda r: r['breakout_pct'] >= 0.03),
        ("放量2-3x", lambda r: 2.0 <= r['vol_ratio'] < 3.0),
        ("放量>=3x", lambda r: r['vol_ratio'] >= 3.0),
    ]:
        subset = [r for r in results if cond(r)]
        if len(subset) >= 5:
            wins_s = sum(1 for r in subset if r['ret_3d'] >= 0.03)
            print(f"  [{name:10s}] n={len(subset):3d} 胜率={wins_s/len(subset):.1%} 3d={np.mean([r['ret_3d'] for r in subset]):+.2%}")

    recent = sorted(results, key=lambda x: x['date'] + x['time'], reverse=True)[:10]
    print(f"\n最近10条:")
    for r in recent:
        print(f"  {r['date']} {r['time']} {r['code']} 日涨={r['day_ret']:+.1%} "
              f"突破={r['breakout_pct']:+.2%} 放量={r['vol_ratio']:.1f}x 3d={r['ret_3d']:+.2%}")
else:
    print("信号不足，无法统计")
