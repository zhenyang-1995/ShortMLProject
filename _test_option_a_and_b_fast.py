# -*- coding: utf-8 -*-
"""
双路验证（高效版）：
A. 改造 Baseline 为"刚启动"策略（日线硬过滤）
B. 基于5分钟K线的超短起爆策略
"""
import json, glob, gzip, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, 'src')
cache_dir = Path('data/cache')
DAY_BARS = {}
MIN5_BARS = {}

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

def get_min5_bars(code):
    if code in MIN5_BARS:
        return MIN5_BARS[code]
    for prefix in ['sh_', 'sz_']:
        p = cache_dir / f"{prefix}{code}_min5.pkl.gz"
        if p.exists():
            try:
                with gzip.open(p, 'rb') as f:
                    bars = pickle.load(f)
                MIN5_BARS[code] = bars
                return bars
            except Exception:
                pass
    return None

def bars_to_arrays(bars):
    """将Bar列表转换为numpy数组，加速计算"""
    n = len(bars)
    opens = np.empty(n)
    highs = np.empty(n)
    lows = np.empty(n)
    closes = np.empty(n)
    vols = np.empty(n)
    dates = []
    for i, b in enumerate(bars):
        opens[i] = b.open
        highs[i] = b.high
        lows[i] = b.low
        closes[i] = b.close
        vols[i] = b.vol
        dates.append(str(b.dt.date() if hasattr(b.dt, 'date') else b.dt))
    return opens, highs, lows, closes, vols, dates

# ==================================================================
# 选项A：日线"刚启动"改造
# ==================================================================
def option_a():
    print("=" * 70)
    print("选项A：日线'刚启动'策略（硬过滤+放量首阳）")
    print("=" * 70)

    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    results = []

    for idx, p in enumerate(day_files):
        if idx % 1000 == 0 and idx > 0:
            print(f"  已扫 {idx}/{len(day_files)} 只，信号 {len(results)}...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        if code.startswith(('300', '301', '688', '689')):
            continue

        bars = get_day_bars(code)
        if bars is None or len(bars) < 80:
            continue

        o, h, l, c, v, dates = bars_to_arrays(bars)
        if np.mean(v[-20:]) < 1:  # 流动性过滤（简化）
            continue

        n = len(c)
        # 向量化计算指标
        ret_1d = np.empty(n)
        ret_1d[0] = 0
        ret_1d[1:] = (c[1:] - c[:-1]) / c[:-1]

        # 5日/20日/60日涨幅
        ret_5d = np.empty(n)
        ret_20d = np.empty(n)
        ret_60d = np.empty(n)
        for i in range(n):
            ret_5d[i] = (c[i] - c[max(0, i-5)]) / c[max(0, i-5)] if i >= 5 else 0
            ret_20d[i] = (c[i] - c[max(0, i-20)]) / c[max(0, i-20)] if i >= 20 else 0
            ret_60d[i] = (c[i] - c[max(0, i-60)]) / c[max(0, i-60)] if i >= 60 else 0

        # 60日位置（向量化）
        pos_60d = np.empty(n)
        for i in range(60, n):
            low_60 = np.min(l[max(0, i-59):i+1])
            high_60 = np.max(h[max(0, i-59):i+1])
            pos_60d[i] = (c[i] - low_60) / (high_60 - low_60) if high_60 > low_60 else 0.5

        # 量比（5日/20日）
        vol_5 = np.empty(n)
        vol_20 = np.empty(n)
        for i in range(20, n):
            vol_5[i] = np.mean(v[max(0, i-4):i+1])
            vol_20[i] = np.mean(v[max(0, i-19):i+1])
        vol_ratio = np.empty(n)
        vol_ratio[20:] = vol_5[20:] / vol_20[20:]

        # 涨停次数（近5日）
        limit_th = 0.10
        is_limit = ret_1d >= limit_th * 0.99
        limit_count = np.empty(n, dtype=int)
        for i in range(n):
            limit_count[i] = np.sum(is_limit[max(0, i-4):i+1])

        # 连板数
        consecutive = np.zeros(n, dtype=int)
        for i in range(1, n):
            if is_limit[i]:
                consecutive[i] = consecutive[i-1] + 1
            else:
                consecutive[i] = 0

        # 扫描起爆点（只扫描2026年，且能计算3天收益）
        for i in range(60, n - 5):
            if not dates[i].startswith('2026'):
                continue

            # 硬过滤
            if ret_1d[i] < 0.03:
                continue
            if vol_ratio[i] < 1.5:
                continue
            if ret_5d[i] >= 0.25:
                continue
            if ret_20d[i] >= 0.40:
                continue
            if pos_60d[i] >= 0.75:
                continue
            if consecutive[i] >= 2:
                continue
            if limit_count[i] >= 3:
                continue

            buy_price = o[i+1]
            if buy_price <= 0:
                continue
            ret3 = c[i+4] / buy_price - 1
            ret5 = c[i+6] / buy_price - 1 if i+6 < n else np.nan

            results.append({
                'code': code, 'date': dates[i],
                'ret_1d': ret_1d[i], 'ret_5d': ret_5d[i], 'ret_20d': ret_20d[i],
                'pos_60d': pos_60d[i], 'vol_ratio': vol_ratio[i],
                'limit_count': limit_count[i], 'consecutive': consecutive[i],
                'ret_3d': ret3, 'ret_5d_out': ret5,
            })

    print(f"\n扫描完成: {len(results)} 个信号")
    return results

# ==================================================================
# 选项B：5分钟起爆（高效版）
# ==================================================================
def option_b():
    print("\n" + "=" * 70)
    print("选项B：5分钟K线起爆策略")
    print("=" * 70)

    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    results = []

    for idx, p in enumerate(day_files):
        if idx % 500 == 0 and idx > 0:
            print(f"  已扫 {idx}/{len(day_files)} 只，信号 {len(results)}...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        if code.startswith(('300', '301', '688', '689')):
            continue

        day_bars = get_day_bars(code)
        min5_bars = get_min5_bars(code)
        if day_bars is None or len(day_bars) < 80:
            continue
        if min5_bars is None or len(min5_bars) < 200:
            continue

        # 日线数据转数组
        d_o, d_h, d_l, d_c, d_v, d_dates = bars_to_arrays(day_bars)
        if np.mean(d_v[-20:]) < 1:
            continue

        # 5分钟数据转数组
        m_o, m_h, m_l, m_c, m_v, m_dates = bars_to_arrays(min5_bars)

        # 建立日线索引映射
        day_index = {d: i for i, d in enumerate(d_dates)}

        n_min5 = len(m_c)
        # 向量化计算5分钟滚动24根最高价
        roll24_high = np.empty(n_min5)
        for i in range(n_min5):
            roll24_high[i] = np.max(m_h[max(0, i-24):i]) if i > 0 else m_h[0]

        # 向量化计算5分钟滚动24根平均成交量
        roll24_vol_avg = np.empty(n_min5)
        for i in range(n_min5):
            roll24_vol_avg[i] = np.mean(m_v[max(0, i-24):i]) if i > 0 else m_v[0]

        # 向量化计算5分钟MA12
        ma12 = np.empty(n_min5)
        for i in range(n_min5):
            ma12[i] = np.mean(m_c[max(0, i-11):i+1])

        # 时间过滤（只保留10:00-14:30的bar）
        time_parts = [d[11:16] if len(d) > 16 else "00:00" for d in m_dates]
        valid_time = np.array(["10:00" <= t <= "14:30" for t in time_parts])

        # 日线指标（批量计算）
        n_day = len(d_c)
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
            if roll24_vol_avg[i] <= 0 or m_v[i] < roll24_vol_avg[i] * 2.0:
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
            ret3 = d_c[di+4] / buy_price - 1 if di+4 < n_day else np.nan
            ret5 = d_c[di+6] / buy_price - 1 if di+6 < n_day else np.nan
            if np.isnan(ret3):
                continue

            results.append({
                'code': code, 'date': day_str, 'time': time_parts[i],
                'day_ret': day_ret if di > 0 else 0,
                'ret_5d': d_ret5[di], 'pos_60d': d_pos60[di],
                'breakout_pct': (m_c[i] - roll24_high[i]) / roll24_high[i],
                'vol_ratio': m_v[i] / roll24_vol_avg[i],
                'ret_3d': ret3, 'ret_5d_out': ret5,
            })

    print(f"\n扫描完成: {len(results)} 个信号")
    return results

# ==================================================================
# 统计输出
# ==================================================================
def stat(name, results):
    n = len(results)
    if n == 0:
        print(f"  [{name}] 无信号")
        return
    wins = sum(1 for r in results if r['ret_3d'] >= 0.03)
    avg3 = np.mean([r['ret_3d'] for r in results])
    avg5 = np.nanmean([r['ret_5d_out'] for r in results])
    print(f"  [{name:20s}] n={n:4d} 胜率={wins/max(1,n):.1%} 3d={avg3:+.2%} 5d={avg5:+.2%}")

# ==================================================================
# 主流程
# ==================================================================
if __name__ == "__main__":
    print("开始扫描...")
    a_results = option_a()
    b_results = option_b()

    print("\n" + "=" * 70)
    print("对比总结")
    print("=" * 70)

    stat("选项A-全部", a_results)
    if len(a_results) >= 5:
        stat("A:1日涨3-7%", [r for r in a_results if 0.03 <= r['ret_1d'] < 0.07])
        stat("A:1日涨7-10%", [r for r in a_results if 0.07 <= r['ret_1d'] < 0.10])
        stat("A:5日涨<10%", [r for r in a_results if r['ret_5d'] < 0.10])
        stat("A:5日涨10-20%", [r for r in a_results if 0.10 <= r['ret_5d'] < 0.20])
        stat("A:60位<0.5", [r for r in a_results if r['pos_60d'] < 0.5])
        stat("A:60位0.5-0.75", [r for r in a_results if 0.5 <= r['pos_60d'] < 0.75])
        stat("A:无连板", [r for r in a_results if r['consecutive'] == 0])
        stat("A:1连板", [r for r in a_results if r['consecutive'] == 1])

    stat("选项B-全部", b_results)
    if len(b_results) >= 5:
        stat("B:10-11点", [r for r in b_results if "10:00" <= r['time'] < "11:00"])
        stat("B:11-11:30", [r for r in b_results if "11:00" <= r['time'] < "11:30"])
        stat("B:13-14点", [r for r in b_results if "13:00" <= r['time'] < "14:00"])
        stat("B:14-14:30", [r for r in b_results if "14:00" <= r['time'] <= "14:30"])
        stat("B:突破<1%", [r for r in b_results if r['breakout_pct'] < 0.01])
        stat("B:突破1-3%", [r for r in b_results if 0.01 <= r['breakout_pct'] < 0.03])
        stat("B:放量2-3x", [r for r in b_results if 2.0 <= r['vol_ratio'] < 3.0])
        stat("B:放量>=3x", [r for r in b_results if r['vol_ratio'] >= 3.0])

    print(f"\n原始Baseline: 23信号 胜率=39.1% 3d=+0.88%")
