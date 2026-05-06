# -*- coding: utf-8 -*-
"""
选项C：N字反包策略搬到5分钟级别
核心逻辑：在5分钟K线上识别"大阳线→回调→反包"结构
买入：次日开盘价（与日线N字反包保持一致）
"""
import glob, gzip, pickle, sys, random
from pathlib import Path
import numpy as np

sys.path.insert(0, 'src')
cache_dir = Path('data/cache')
random.seed(42)

# 获取所有有min5数据的股票，随机选500只
min5_files = glob.glob(str(cache_dir / '*_min5.pkl.gz'))
all_codes = []
for p in min5_files:
    stem = Path(p).stem.replace('_min5', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
    if not stem.startswith(('300', '301', '688', '689')):
        all_codes.append(stem)
selected = random.sample(all_codes, min(500, len(all_codes)))
print(f"扫描股票: {len(selected)} 只")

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
    d_o = np.array([b.open for b in day_bars])
    d_c = np.array([b.close for b in day_bars])
    d_h = np.array([b.high for b in day_bars])
    d_l = np.array([b.low for b in day_bars])
    d_dates = [str(b.dt.date() if hasattr(b.dt, 'date') else b.dt) for b in day_bars]

    # 5分钟转数组
    n_min5 = len(min5_bars)
    m_o = np.array([b.open for b in min5_bars])
    m_c = np.array([b.close for b in min5_bars])
    m_h = np.array([b.high for b in min5_bars])
    m_l = np.array([b.low for b in min5_bars])
    m_v = np.array([b.vol for b in min5_bars])
    m_dates = [str(b.dt) for b in min5_bars]
    m_times = [d[11:16] if len(d) > 16 else "00:00" for d in m_dates]

    # 建立交易日映射: 日期 -> [min5起始索引, 结束索引]
    day_to_min5 = {}
    for i, d in enumerate(m_dates):
        day_str = d[:10]
        if day_str not in day_to_min5:
            day_to_min5[day_str] = [i, i]
        else:
            day_to_min5[day_str][1] = i

    # 日线指标（60日后）
    d_ret5 = np.empty(n_day)
    d_pos60 = np.empty(n_day)
    for i in range(60, n_day):
        d_ret5[i] = (d_c[i] - d_c[max(0, i-5)]) / d_c[max(0, i-5)] if i >= 5 else 0
        low60 = np.min(d_l[max(0, i-59):i+1])
        high60 = np.max(d_h[max(0, i-59):i+1])
        d_pos60[i] = (d_c[i] - low60) / (high60 - low60) if high60 > low60 else 0.5

    # 扫描每个交易日
    for day_idx in range(60, n_day - 3):  # 确保能计算3天收益
        day_str = d_dates[day_idx]
        if not day_str.startswith('2026'):
            continue

        # 日线硬过滤
        if d_ret5[day_idx] >= 0.20 or d_pos60[day_idx] >= 0.75:
            continue

        if day_str not in day_to_min5:
            continue
        s, e = day_to_min5[day_str]
        if e - s < 20:  # 当天交易数据不足
            continue

        # 提取当日5分钟数据
        c = m_c[s:e+1]
        h = m_h[s:e+1]
        l = m_l[s:e+1]
        v = m_v[s:e+1]
        times = m_times[s:e+1]
        n = len(c)

        # 计算5分钟涨跌幅
        ret = np.empty(n)
        ret[0] = (c[0] - m_c[s-1]) / m_c[s-1] if s > 0 else 0
        ret[1:] = (c[1:] - c[:-1]) / c[:-1]

        # 计算5分钟MA12（1小时）
        ma12 = np.empty(n)
        for i in range(n):
            global_i = s + i
            ma12[i] = np.mean(m_c[max(0, global_i-11):global_i+1])

        # 大阳线阈值
        limit_ret = 0.02  # 5分钟涨2%算大阳线

        # 扫描大阳线
        for i in range(n):
            # 大阳线必须在9:35-13:30之间（给足回调+反包时间）
            if times[i] < "09:35" or times[i] > "13:30":
                continue

            # 大阳线条件
            if ret[i] < limit_ret:
                continue

            # 排除下一根继续大涨（连涨）
            if i + 1 < n and ret[i+1] >= limit_ret * 0.5:
                continue

            limit_bar_close = c[i]
            limit_bar_low = l[i]

            # 回调期：i+1 到 min(i+24, n-1)
            end_j = min(i + 24, n - 1)
            if end_j <= i + 1:
                continue

            pullback_bars = c[i+1:end_j+1]
            pullback_lows = l[i+1:end_j+1]

            # 回调深度（收盘低点相对大阳线收盘）
            pullback_close_low = np.min(pullback_bars)
            depth = (pullback_close_low - limit_bar_close) / limit_bar_close
            if not (-0.03 <= depth <= -0.015):
                continue

            # 必须跌破大阳线低点≥1%
            min_low = np.min(pullback_lows)
            if min_low >= limit_bar_low * 0.99:
                continue

            # 反包：后续某根K线收盘收回大阳线低点的99%
            reclaimed = False
            reclaim_idx = -1
            for k in range(i + 2, end_j + 1):
                if c[k] >= limit_bar_low * 0.99:
                    # 检查是否靠近MA12
                    if ma12[k] > 0 and 0.95 <= c[k] / ma12[k] <= 1.05:
                        reclaimed = True
                        reclaim_idx = k
                        break

            if not reclaimed:
                continue

            # 反包K线时间不能太晚（必须在14:30前，给次日留出买入预期）
            if times[reclaim_idx] > "14:30":
                continue

            # 买入：次日开盘价
            buy_price = d_o[day_idx + 1]
            if buy_price <= 0:
                continue
            ret3 = d_c[day_idx + 4] / buy_price - 1 if day_idx + 4 < n_day else np.nan
            ret5 = d_c[day_idx + 6] / buy_price - 1 if day_idx + 6 < n_day else np.nan
            if np.isnan(ret3):
                continue

            results.append({
                'code': code,
                'date': day_str,
                'time': times[i],
                'reclaim_time': times[reclaim_idx],
                'day_ret': (d_c[day_idx] - d_c[day_idx-1]) / d_c[day_idx-1] if day_idx > 0 else 0,
                'ret_5d': d_ret5[day_idx],
                'pos_60d': d_pos60[day_idx],
                'limit_ret': ret[i],
                'depth': depth,
                'reclaim_bar': reclaim_idx - i,
                'ret_3d': ret3,
                'ret_5d_out': ret5,
            })

print(f"\n扫描完成: {len(results)} 个5分钟N字反包信号")

if len(results) >= 5:
    wins = sum(1 for r in results if r['ret_3d'] >= 0.03)
    avg3 = np.mean([r['ret_3d'] for r in results])
    avg5 = np.nanmean([r['ret_5d_out'] for r in results])
    print(f"[全部] n={len(results)} 胜率={wins/len(results):.1%} 3d={avg3:+.2%} 5d={avg5:+.2%}")

    for name, cond in [
        ("大阳线2-3%", lambda r: 0.02 <= r['limit_ret'] < 0.03),
        ("大阳线3-5%", lambda r: 0.03 <= r['limit_ret'] < 0.05),
        ("大阳线>=5%", lambda r: r['limit_ret'] >= 0.05),
        ("回调1.5-2%", lambda r: -0.02 <= r['depth'] < -0.015),
        ("回调2-3%", lambda r: -0.03 <= r['depth'] < -0.02),
        ("反包<6根", lambda r: r['reclaim_bar'] <= 6),
        ("反包6-12根", lambda r: 6 < r['reclaim_bar'] <= 12),
        ("反包12-24根", lambda r: 12 < r['reclaim_bar'] <= 24),
        ("10:00前大阳线", lambda r: r['time'] < "10:00"),
        ("10:00-11:00", lambda r: "10:00" <= r['time'] < "11:00"),
        ("11:00-13:30", lambda r: "11:00" <= r['time'] <= "13:30"),
    ]:
        subset = [r for r in results if cond(r)]
        if len(subset) >= 5:
            wins_s = sum(1 for r in subset if r['ret_3d'] >= 0.03)
            print(f"  [{name:14s}] n={len(subset):4d} 胜率={wins_s/len(subset):.1%} 3d={np.mean([r['ret_3d'] for r in subset]):+.2%}")

    recent = sorted(results, key=lambda x: x['date'] + x['time'], reverse=True)[:15]
    print(f"\n最近15条信号:")
    for r in recent:
        print(f"  {r['date']} {r['time']}->{r['reclaim_time']} {r['code']} "
              f"大阳={r['limit_ret']:+.1%} 回调={r['depth']:+.1%} 反包={r['reclaim_bar']}根 "
              f"3d={r['ret_3d']:+.2%}")
else:
    print("信号不足，无法统计")

print(f"\n对比参考:")
print(f"  日线N字反包(黄金区间): 胜率46.2% 3d=+7.01% (2026年1-4月)")
print(f"  原始Baseline:           胜率39.1% 3d=+0.88%")
