# -*- coding: utf-8 -*-
"""
日线N字反包 + 5分钟开盘确认 回测
对比：无条件次日开盘买入 vs 5分钟确认后买入
"""
import glob, gzip, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, 'src')
cache_dir = Path('data/cache')

# ==================================================================
# 参数
# ==================================================================
MA_WINDOWS = [3, 5, 7, 10, 13]
BREAK_LOW_PCT = 0.02
RECLAIM_PCT = 0.99
DEPTH_MIN = -0.06
DEPTH_MAX = -0.04
MA_RANGE = (0.93, 1.07)

LIMIT_TH = 0.10  # 主板涨停阈值
CYB_LIMIT_TH = 0.20  # 创业板/科创板

# ==================================================================
# 工具函数
# ==================================================================
def ma_vec(arr, w):
    c = np.cumsum(arr, dtype=float)
    c[w:] = c[w:] - c[:-w]
    out = np.full_like(arr, np.nan)
    out[w-1:] = c[w-1:] / w
    return out

def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)

# ==================================================================
# 1. 日线N字反包扫描
# ==================================================================
def scan_day_n_shape(years):
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    signals = []

    for idx, p in enumerate(day_files):
        if idx % 1000 == 0 and idx > 0:
            print(f"  已扫 {idx} 只，信号 {len(signals)}...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        # 排除创业板/科创板/ST（简化，实际应加载ST列表）
        if code.startswith(('300', '301', '688', '689')):
            continue

        try:
            bars = load_bars(p)
        except Exception:
            continue
        if len(bars) < 80:
            continue

        dates = np.array([b.dt.year if hasattr(b.dt, 'year') else int(str(b.dt)[:4]) for b in bars])
        if not any(np.any(dates == y) for y in years):
            continue

        recent_amount = np.array([b.amount for b in bars[-20:]])
        if np.mean(recent_amount) < 30_000_000:
            continue

        closes = np.array([b.close for b in bars], dtype=float)
        n = len(bars)
        mas_all = {w: ma_vec(closes, w) for w in [3, 5, 7, 10, 13, 20, 60]}

        prev_closes = np.roll(closes, 1)
        prev_closes[0] = closes[0]

        limit_th = CYB_LIMIT_TH if code.startswith(('300', '301', '688', '689')) else LIMIT_TH

        for li in range(1, n - 12):
            if dates[li] not in years:
                continue

            ret = (closes[li] - prev_closes[li]) / prev_closes[li]
            is_limit = ret >= limit_th and not (code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13)
            if not is_limit:
                continue

            # 次日不连板
            if li + 1 < n:
                ret2 = (closes[li + 1] - closes[li]) / closes[li]
                if (code.startswith(('300', '301', '688', '689')) and ret2 >= 0.19) or \
                   (not code.startswith(('300', '301', '688', '689')) and ret2 >= 0.095):
                    continue

            limit_bar = bars[li]
            limit_low = limit_bar.low
            limit_close = limit_bar.close

            for ci in range(li + 1, min(li + 12, n - 5)):
                pullback_bars = bars[li + 1:ci + 1]
                if len(pullback_bars) < 2:
                    continue

                pullback_low = min(b.low for b in pullback_bars)
                if pullback_low >= limit_low * (1 - BREAK_LOW_PCT):
                    continue
                if closes[ci] < limit_low * RECLAIM_PCT:
                    continue

                depth = (min(b.close for b in pullback_bars) - limit_close) / limit_close
                if not (DEPTH_MIN <= depth <= DEPTH_MAX):
                    continue

                best_w = None
                best_dist = float('inf')
                for w in MA_WINDOWS:
                    if np.isnan(mas_all[w][ci]):
                        continue
                    ratio = closes[ci] / mas_all[w][ci]
                    if MA_RANGE[0] <= ratio <= MA_RANGE[1]:
                        dist = abs(ratio - 1.0)
                        if dist < best_dist:
                            best_dist = dist
                            best_w = w
                if best_w is None:
                    continue

                buy_idx = ci + 1
                if buy_idx >= n:
                    continue

                # 记录信号
                signals.append({
                    'code': code,
                    'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                    'buy_idx_in_bars': buy_idx,
                    'all_day_bars': bars,  # 引用，用于后续计算收益
                })
                break  # 每个涨停只取第一个符合条件的反包

    return signals

# ==================================================================
# 2. 5分钟开盘确认
# ==================================================================
def check_min5_confirm(code, buy_date_str):
    """
    检查买入日当天09:30-10:00是否有5分钟放量上涨确认
    返回: (是否确认, 买入价, 确认时间)
    """
    min5_bars = None
    for prefix in ['sh_', 'sz_']:
        mp = cache_dir / f"{prefix}{code}_min5.pkl.gz"
        if mp.exists():
            try:
                with gzip.open(mp, 'rb') as f:
                    min5_bars = pickle.load(f)
            except Exception:
                pass
            break
    if min5_bars is None or len(min5_bars) < 50:
        return False, 0, ""

    # 找到买入日对应的5分钟K线
    day_bars = []
    for b in min5_bars:
        d = str(b.dt)
        if d.startswith(buy_date_str):
            day_bars.append(b)

    if len(day_bars) < 10:  # 至少要有开盘后2根
        return False, 0, ""

    # 开盘后30分钟 = 前6根5分钟K线 (09:30, 09:35, 09:40, 09:45, 09:50, 09:55)
    # 实际数据中第一根可能是09:30或09:35
    open_price = day_bars[0].open

    # 计算前24根5分钟平均成交量（用于放量判断）
    # 找到day_bars[0]在min5_bars中的索引
    start_idx = None
    for i, b in enumerate(min5_bars):
        if str(b.dt).startswith(buy_date_str):
            start_idx = i
            break
    if start_idx is None or start_idx < 24:
        return False, 0, ""

    prev24_vol = np.mean([min5_bars[j].vol for j in range(start_idx - 24, start_idx)])

    # 检查开盘后30分钟内是否有确认信号
    for i in range(min(6, len(day_bars))):
        b = day_bars[i]
        time_str = str(b.dt)[11:16] if len(str(b.dt)) > 16 else ""

        # 确认条件：
        # 1. 收盘价 > 开盘价（阳线）
        # 2. 涨幅 >= 0.5%
        # 3. 成交量 >= 前24根平均的1.5倍
        # 4. 收盘价 >= 当日开盘价（已翻红）
        if b.close <= b.open:
            continue
        if (b.close - b.open) / b.open < 0.005:
            continue
        if b.vol < prev24_vol * 1.5:
            continue
        if b.close < open_price:
            continue

        return True, b.close, time_str

    return False, 0, ""

# ==================================================================
# 3. 回测主流程
# ==================================================================
def backtest():
    print("=" * 70)
    print("日线N字反包 + 5分钟开盘确认 回测")
    print("=" * 70)

    print("\n[1/3] 扫描日线N字反包信号...")
    signals = scan_day_n_shape([2026])
    print(f"  找到 {len(signals)} 个潜在信号")

    if len(signals) < 10:
        print("信号不足")
        return

    # 基线：无条件次日开盘买入
    baseline = []
    # 5分钟确认后买入
    confirmed = []
    # 5分钟未确认的信号（用于对比这些信号本身有多差）
    unconfirmed = []

    print("\n[2/3] 检查5分钟开盘确认...")
    for s in signals:
        bars = s['all_day_bars']
        buy_idx = s['buy_idx_in_bars']
        code = s['code']
        buy_date = s['buy_date']

        # 基线收益（次日开盘买入）
        if buy_idx < len(bars):
            buy_price = bars[buy_idx].open
            if buy_price > 0 and buy_idx + 3 < len(bars):
                ret3 = bars[buy_idx + 3].close / buy_price - 1
                ret5 = bars[buy_idx + 5].close / buy_price - 1 if buy_idx + 5 < len(bars) else np.nan
                baseline.append({'ret_3d': ret3, 'ret_5d': ret5, 'code': code, 'date': buy_date})

        # 5分钟确认
        ok, confirm_price, confirm_time = check_min5_confirm(code, buy_date)
        if ok and confirm_price > 0:
            # 计算确认价买入后的收益
            # 确认价是买入日当天某根5分钟K线的收盘价
            # 3天后收益 = bars[buy_idx + 3].close / confirm_price - 1
            if buy_idx + 3 < len(bars):
                ret3_c = bars[buy_idx + 3].close / confirm_price - 1
                ret5_c = bars[buy_idx + 5].close / confirm_price - 1 if buy_idx + 5 < len(bars) else np.nan
                confirmed.append({
                    'ret_3d': ret3_c, 'ret_5d': ret5_c,
                    'code': code, 'date': buy_date, 'time': confirm_time,
                    'buy_price': confirm_price, 'open_price': bars[buy_idx].open
                })
        else:
            # 未确认的信号，也记录其基线收益用于对比
            if buy_idx < len(bars) and buy_idx + 3 < len(bars):
                buy_price = bars[buy_idx].open
                ret3 = bars[buy_idx + 3].close / buy_price - 1
                unconfirmed.append({'ret_3d': ret3, 'code': code, 'date': buy_date})

    print(f"  基线信号: {len(baseline)}")
    print(f"  5分钟确认通过: {len(confirmed)}")
    print(f"  5分钟未通过: {len(unconfirmed)}")

    # ==================================================================
    # 4. 统计输出
    # ==================================================================
    print("\n" + "=" * 70)
    print("回测结果对比")
    print("=" * 70)

def stat(name, items):
    n = len(items)
    if n == 0:
        print(f"  [{name:20s}] 无信号")
        return
    wins = sum(1 for x in items if x['ret_3d'] >= 0.03)
    avg3 = np.mean([x['ret_3d'] for x in items])
    avg5 = np.nanmean([x['ret_5d'] for x in items if 'ret_5d' in x and not np.isnan(x['ret_5d'])])
    print(f"  [{name:20s}] n={n:3d} 胜率={wins/max(1,n):.1%} 3d={avg3:+.2%} 5d={avg5:+.2%}")

    stat("基线(无条件买入)", baseline)
    stat("5分钟确认后买入", confirmed)
    stat("未确认的信号", unconfirmed)

    # 深入分析：确认买入 vs 开盘价买入的价差
    if confirmed:
        price_premium = np.mean([(c['buy_price'] - c['open_price']) / c['open_price'] for c in confirmed])
        print(f"\n  5分钟确认买入价相对开盘价溢价: {price_premium:+.2%}")

    # 确认信号的时间分布
    if confirmed:
        time_dist = {}
        for c in confirmed:
            t = c.get('time', '')
            bucket = t[:4] + '0' if len(t) >= 4 else 'unknown'
            time_dist[bucket] = time_dist.get(bucket, 0) + 1
        print(f"\n  确认时间分布:")
        for t, cnt in sorted(time_dist.items()):
            subset = [c for c in confirmed if c.get('time', '').startswith(t[:3])]
            if subset:
                wins_t = sum(1 for x in subset if x['ret_3d'] >= 0.03)
                avg_t = np.mean([x['ret_3d'] for x in subset])
                print(f"    {t}: {cnt}只 胜率={wins_t/len(subset):.1%} 3d={avg_t:+.2%}")

    # 最近10条确认信号
    if confirmed:
        recent = sorted(confirmed, key=lambda x: x['date'], reverse=True)[:10]
        print(f"\n  最近10条确认信号:")
        for c in recent:
            print(f"    {c['date']} {c['code']} 确认时间={c.get('time','')} "
                  f"开盘={c['open_price']:.2f} 买入={c['buy_price']:.2f} "
                  f"3d={c['ret_3d']:+.2%}")

if __name__ == "__main__":
    backtest()
