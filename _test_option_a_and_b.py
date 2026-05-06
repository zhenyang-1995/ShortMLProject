# -*- coding: utf-8 -*-
"""
双路验证：
A. 改造 Baseline 为"刚启动"策略（日线硬过滤）
B. 基于5分钟K线的超短起爆策略
"""
import json, glob, gzip, pickle, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

sys.path.insert(0, 'src')

cache_dir = Path('data/cache')

# ==================================================================
# 工具函数
# ==================================================================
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

def compute_day_return(bars, sig_idx, hold_days=3):
    """从日线数据计算T+1开盘买入，hold_days后收盘卖出的收益"""
    if sig_idx is None or sig_idx + 1 >= len(bars):
        return None
    buy_price = bars[sig_idx + 1].open
    if buy_price <= 0:
        return None
    sell_idx = sig_idx + 1 + hold_days
    if sell_idx >= len(bars):
        return None
    return bars[sell_idx].close / buy_price - 1

# ==================================================================
# 选项A：日线"刚启动"改造
# ==================================================================
def option_a_day_breakout():
    print("=" * 80)
    print("选项A：日线'刚启动'策略改造")
    print("=" * 80)

    # 扫描所有日线数据中的潜在起爆点
    # 定义：某交易日出现放量大涨，但前期涨幅不大
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    results = []

    for idx, p in enumerate(day_files):
        if idx % 1000 == 0 and idx > 0:
            print(f"  已扫 {idx} 只...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        # 排除创业板/科创板/ST
        if code.startswith(('300', '301', '688', '689')):
            continue

        bars = get_day_bars(code)
        if bars is None or len(bars) < 80:
            continue

        # 流动性
        if np.mean([b.amount for b in bars[-20:]]) < 30_000_000:
            continue

        for i in range(60, len(bars) - 5):
            # 只扫描2026年的信号
            year = bars[i].dt.year if hasattr(bars[i].dt, 'year') else int(str(bars[i].dt)[:4])
            if year != 2026:
                continue

            today = bars[i]

            # 当日涨幅
            if i < 1:
                continue
            prev = bars[i-1]
            ret_1d = (today.close - prev.close) / prev.close

            # 5日/10日/20日/60日涨幅
            ret_5d = (today.close - bars[i-5].close) / bars[i-5].close
            ret_10d = (today.close - bars[i-10].close) / bars[i-10].close
            ret_20d = (today.close - bars[i-20].close) / bars[i-20].close
            ret_60d = (today.close - bars[i-60].close) / bars[i-60].close

            # 60日位置
            low_60 = min(b.low for b in bars[max(0, i-59):i+1])
            high_60 = max(b.high for b in bars[max(0, i-59):i+1])
            pos_60d = (today.close - low_60) / (high_60 - low_60) if high_60 > low_60 else 0.5

            # 量比
            recent_vol = np.mean([b.vol for b in bars[i-4:i+1]])
            avg_vol_20 = np.mean([b.vol for b in bars[max(0, i-19):i+1]])
            vol_ratio = recent_vol / avg_vol_20 if avg_vol_20 > 0 else 1.0

            # 涨停次数（近5日）
            limit_threshold = 0.20 if code.startswith(('300', '688')) else 0.10
            limit_count = 0
            for j in range(max(1, i-4), i+1):
                if (bars[j].close - bars[j-1].close) / bars[j-1].close >= limit_threshold * 0.99:
                    limit_count += 1

            # 连板数
            consecutive = 0
            for j in range(i, 0, -1):
                if (bars[j].close - bars[j-1].close) / bars[j-1].close >= limit_threshold * 0.99:
                    consecutive += 1
                else:
                    break

            # ===== 起爆定义（刚启动）=====
            # 当日必须放量上涨
            if ret_1d < 0.03:
                continue
            if vol_ratio < 1.5:
                continue

            # 硬切断：拒绝已经涨太多的
            if ret_5d >= 0.25:
                continue
            if ret_20d >= 0.40:
                continue
            if pos_60d >= 0.75:
                continue
            if consecutive >= 2:
                continue
            if limit_count >= 3:
                continue

            # 计算收益
            ret_3d = compute_day_return(bars, i, 3)
            ret_5d_out = compute_day_return(bars, i, 5)
            if ret_3d is None:
                continue

            results.append({
                'code': code,
                'date': str(bars[i].dt.date() if hasattr(bars[i].dt, 'date') else bars[i].dt),
                'ret_1d': ret_1d,
                'ret_5d': ret_5d,
                'ret_20d': ret_20d,
                'pos_60d': pos_60d,
                'vol_ratio': vol_ratio,
                'limit_count': limit_count,
                'consecutive': consecutive,
                'ret_3d': ret_3d,
                'ret_5d_out': ret_5d_out,
            })

    print(f"\n扫描完成，共找到 {len(results)} 个'刚启动'信号（2026年）")

    if len(results) < 10:
        print("信号太少，无法统计")
        return results

    # 统计
    wins = sum(1 for r in results if r['ret_3d'] >= 0.03)
    print(f"\n[选项A-全部] 信号:{len(results)} 胜率:{wins/len(results):.1%} "
          f"3d={np.mean([r['ret_3d'] for r in results]):+.2%} "
          f"5d={np.mean([r['ret_5d_out'] for r in results if r['ret_5d_out'] is not None]):+.2%}")

    # 按特征分组
    for name, cond in [
        ("1日涨幅3-7%", lambda r: 0.03 <= r['ret_1d'] < 0.07),
        ("1日涨幅7-10%", lambda r: 0.07 <= r['ret_1d'] < 0.10),
        ("1日涨幅>=10%", lambda r: r['ret_1d'] >= 0.10),
        ("5日涨幅<10%", lambda r: r['ret_5d'] < 0.10),
        ("5日涨幅10-20%", lambda r: 0.10 <= r['ret_5d'] < 0.20),
        ("5日涨幅20-25%", lambda r: 0.20 <= r['ret_5d'] < 0.25),
        ("60日位置<0.5", lambda r: r['pos_60d'] < 0.5),
        ("60日位置0.5-0.75", lambda r: 0.5 <= r['pos_60d'] < 0.75),
        ("涨停1次", lambda r: r['limit_count'] == 1),
        ("涨停2次", lambda r: r['limit_count'] == 2),
        ("无连板", lambda r: r['consecutive'] == 0),
        ("1连板", lambda r: r['consecutive'] == 1),
    ]:
        subset = [r for r in results if cond(r)]
        if len(subset) >= 5:
            wins_s = sum(1 for r in subset if r['ret_3d'] >= 0.03)
            print(f"  [{name:15s}] n={len(subset):3d} 胜率={wins_s/len(subset):.1%} "
                  f"3d={np.mean([r['ret_3d'] for r in subset]):+.2%}")

    # 展示最近10条信号
    recent = sorted(results, key=lambda x: x['date'], reverse=True)[:10]
    print(f"\n最近10条信号:")
    for r in recent:
        print(f"  {r['date']} {r['code']} 1d={r['ret_1d']:+.1%} 5d={r['ret_5d']:+.1%} "
              f"60pos={r['pos_60d']:.2f} 涨停={r['limit_count']} 连板={r['consecutive']} "
              f"3d收益={r['ret_3d']:+.2%}")

    return results


# ==================================================================
# 选项B：5分钟起爆策略
# ==================================================================
def option_b_min5_breakout():
    print("\n" + "=" * 80)
    print("选项B：基于5分钟K线的超短起爆策略")
    print("=" * 80)

    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    results = []

    for idx, p in enumerate(day_files):
        if idx % 500 == 0 and idx > 0:
            print(f"  已扫 {idx} 只...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        if code.startswith(('300', '301', '688', '689')):
            continue

        day_bars = get_day_bars(code)
        min5_bars = get_min5_bars(code)
        if day_bars is None or len(day_bars) < 80:
            continue
        if min5_bars is None or len(min5_bars) < 100:
            continue

        if np.mean([b.amount for b in day_bars[-20:]]) < 30_000_000:
            continue

        # 建立日线索引映射
        day_index = {}
        for i, b in enumerate(day_bars):
            d = str(b.dt.date() if hasattr(b.dt, 'date') else b.dt)
            day_index[d] = i

        # 扫描5分钟K线
        # 起爆定义：某根5分钟K线放量突破前24根（2小时）高点
        for i in range(48, len(min5_bars) - 1):
            mb = min5_bars[i]
            # 只交易时间内的bar（9:30-11:30, 13:00-15:00）
            # 跳过开盘前30分钟（9:30-10:00）和尾盘最后15分钟（14:45-15:00）
            t = str(mb.dt)
            time_part = t[11:16] if len(t) > 16 else ""
            if time_part < "10:00" or time_part > "14:30":
                continue

            # 对应的日线日期
            day_str = t[:10]
            if day_str not in day_index:
                continue
            di = day_index[day_str]
            if di < 60 or di >= len(day_bars) - 5:
                continue

            # 日线硬过滤（不在高位）
            day_bar = day_bars[di]
            ret_5d = (day_bar.close - day_bars[di-5].close) / day_bars[di-5].close
            low_60 = min(b.low for b in day_bars[max(0, di-59):di+1])
            high_60 = max(b.high for b in day_bars[max(0, di-59):di+1])
            pos_60d = (day_bar.close - low_60) / (high_60 - low_60) if high_60 > low_60 else 0.5
            if ret_5d >= 0.20 or pos_60d >= 0.75:
                continue

            # 5分钟突破条件
            prev_high = max(min5_bars[j].high for j in range(i-24, i))
            if mb.close <= prev_high * 1.005:  # 收盘价突破前高至少0.5%
                continue

            # 放量条件
            prev_vol_avg = np.mean([min5_bars[j].vol for j in range(i-24, i)])
            if prev_vol_avg <= 0 or mb.vol < prev_vol_avg * 2.0:
                continue

            # 5分钟MA12
            ma12 = np.mean([min5_bars[j].close for j in range(max(0, i-11), i+1)])
            if mb.close < ma12:
                continue

            # 当日日线涨幅不能太大（避免追高）
            if di > 0:
                day_ret = (day_bar.close - day_bars[di-1].close) / day_bars[di-1].close
                if day_ret >= 0.07:
                    continue

            # 买入：起爆当日收盘价（或次日开盘，这里用次日开盘）
            ret_3d = compute_day_return(day_bars, di, 3)
            ret_5d_out = compute_day_return(day_bars, di, 5)
            if ret_3d is None:
                continue

            results.append({
                'code': code,
                'date': day_str,
                'time': time_part,
                'day_ret': day_ret if di > 0 else 0,
                'ret_5d': ret_5d,
                'pos_60d': pos_60d,
                'breakout_pct': (mb.close - prev_high) / prev_high,
                'vol_ratio': mb.vol / prev_vol_avg,
                'ret_3d': ret_3d,
                'ret_5d_out': ret_5d_out,
            })

    print(f"\n扫描完成，共找到 {len(results)} 个5分钟起爆信号（2026年）")

    if len(results) < 10:
        print("信号太少，无法统计")
        return results

    wins = sum(1 for r in results if r['ret_3d'] >= 0.03)
    print(f"\n[选项B-全部] 信号:{len(results)} 胜率:{wins/len(results):.1%} "
          f"3d={np.mean([r['ret_3d'] for r in results]):+.2%} "
          f"5d={np.mean([r['ret_5d_out'] for r in results if r['ret_5d_out'] is not None]):+.2%}")

    # 按时间分组
    for time_range, cond in [
        ("10:00-11:00", lambda r: "10:00" <= r['time'] < "11:00"),
        ("11:00-11:30", lambda r: "11:00" <= r['time'] < "11:30"),
        ("13:00-14:00", lambda r: "13:00" <= r['time'] < "14:00"),
        ("14:00-14:30", lambda r: "14:00" <= r['time'] <= "14:30"),
    ]:
        subset = [r for r in results if cond(r)]
        if len(subset) >= 5:
            wins_s = sum(1 for r in subset if r['ret_3d'] >= 0.03)
            print(f"  [{time_range:12s}] n={len(subset):3d} 胜率={wins_s/len(subset):.1%} "
                  f"3d={np.mean([r['ret_3d'] for r in subset]):+.2%}")

    # 按突破幅度分组
    for name, cond in [
        ("突破<1%", lambda r: r['breakout_pct'] < 0.01),
        ("突破1-3%", lambda r: 0.01 <= r['breakout_pct'] < 0.03),
        ("突破>=3%", lambda r: r['breakout_pct'] >= 0.03),
        ("放量2-3x", lambda r: 2.0 <= r['vol_ratio'] < 3.0),
        ("放量>=3x", lambda r: r['vol_ratio'] >= 3.0),
    ]:
        subset = [r for r in results if cond(r)]
        if len(subset) >= 5:
            wins_s = sum(1 for r in subset if r['ret_3d'] >= 0.03)
            print(f"  [{name:12s}] n={len(subset):3d} 胜率={wins_s/len(subset):.1%} "
                  f"3d={np.mean([r['ret_3d'] for r in subset]):+.2%}")

    recent = sorted(results, key=lambda x: x['date'] + x['time'], reverse=True)[:10]
    print(f"\n最近10条信号:")
    for r in recent:
        print(f"  {r['date']} {r['time']} {r['code']} 日涨={r['day_ret']:+.1%} "
              f"突破={r['breakout_pct']:+.2%} 放量={r['vol_ratio']:.1f}x "
              f"3d={r['ret_3d']:+.2%}")

    return results


# ==================================================================
# 主流程
# ==================================================================
if __name__ == "__main__":
    a_results = option_a_day_breakout()
    b_results = option_b_min5_breakout()

    print("\n" + "=" * 80)
    print("对比总结")
    print("=" * 80)
    print(f"\n选项A（日线刚启动）: {len(a_results)} 信号")
    if len(a_results) >= 5:
        wins_a = sum(1 for r in a_results if r['ret_3d'] >= 0.03)
        print(f"  胜率={wins_a/len(a_results):.1%} 3d={np.mean([r['ret_3d'] for r in a_results]):+.2%}")

    print(f"\n选项B（5分钟起爆）:  {len(b_results)} 信号")
    if len(b_results) >= 5:
        wins_b = sum(1 for r in b_results if r['ret_3d'] >= 0.03)
        print(f"  胜率={wins_b/len(b_results):.1%} 3d={np.mean([r['ret_3d'] for r in b_results]):+.2%}")

    print(f"\n原始Baseline:        23 信号")
    print(f"  胜率=39.1% 3d=+0.88%")
