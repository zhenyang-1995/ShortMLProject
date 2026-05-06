"""
双模型回测（快速版）：MA10回踩 + N字反包
优化：预计算MA/涨停日，只检查候选窗口，批量预测
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from datetime import date
from collections import defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / 'src'))
warnings.filterwarnings('ignore')

# ============ 配置 ============
MA_WINDOW = 10
MA_SCORE_THRESH = 0.70
MIN_AMOUNT = 30_000_000
HOLD_DAYS_MA = 5
HOLD_DAYS_N = 3
WIN_THRESH = 0.03
MIN_HISTORY = 80
PRICE_VS_MA_LOW = 0.93
PRICE_VS_MA_HIGH = 1.03

FEAT_NAMES = [
    'limit_ret', 'limit_vs_ma5', 'limit_vs_ma10', 'limit_vs_ma20', 'limit_vs_ma60',
    'limit_vol_ratio', 'pullback_days', 'pullback_depth', 'max_daily_drop', 'yin_ratio',
    'pullback_vol_ratio', 'close_vs_maX', 'limit_vs_maX', 'close_vs_ma5', 'close_vs_ma10',
    'close_vs_ma20', 'close_vs_ma60', 'close_bar_body', 'close_bar_amp',
    'close_bar_shadow_lower', 'close_bar_shadow_upper', 'close_vol_ratio',
    'close_vol_vs_limit', 'limit_to_close_ret', 'ma5_vs_ma10', 'ma10_vs_ma20',
    'ma20_vs_ma60', 'is_cyb', 'is_kcb', 'ma_window'
]

# ============ 工具函数 ============
def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)

def get_board(code):
    if code.startswith(('300', '301')): return '创业板'
    if code.startswith(('688', '689')): return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')): return '主板'
    return '其他'

def is_limit_up(bar, prev_close, code):
    if prev_close <= 0: return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold

def compute_ma(arr, window):
    arr = np.array(arr, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma

def extract_features_ma(bars, limit_idx, close_idx, code, ma_window, ma, ma5, ma10, ma20, ma60):
    limit_bar = bars[limit_idx]
    close_bar = bars[close_idx]
    closes = [b.close for b in bars]
    vols = [b.vol for b in bars]
    pullback_bars = bars[limit_idx+1:close_idx+1]
    pullback_vols = [b.vol for b in pullback_bars]
    pullback_closes = [b.close for b in pullback_bars]

    feats = {}
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx-1].close) / bars[limit_idx-1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
    feats['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0
    avg_vol_pre5 = np.mean(vols[limit_idx-5:limit_idx]) if limit_idx >= 5 else vols[limit_idx]
    feats['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close if pullback_bars else 0
    if len(pullback_closes) > 1:
        max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] for j in range(1, len(pullback_closes)))
    else:
        max_daily_drop = 0
    feats['max_daily_drop'] = max_daily_drop
    yin_count = sum(1 for b in pullback_bars if b.close < b.open)
    feats['yin_ratio'] = yin_count / len(pullback_bars) if pullback_bars else 0
    avg_pullback_vol = np.mean(pullback_vols) if pullback_vols else limit_bar.vol
    feats['pullback_vol_ratio'] = avg_pullback_vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
    feats['close_vs_maX'] = close_bar.close / ma[close_idx] if not np.isnan(ma[close_idx]) else 1.0
    feats['limit_vs_maX'] = limit_bar.close / ma[limit_idx] if not np.isnan(ma[limit_idx]) else 1.0
    feats['close_vs_ma5'] = close_bar.close / ma5[close_idx] if not np.isnan(ma5[close_idx]) else 1.0
    feats['close_vs_ma10'] = close_bar.close / ma10[close_idx] if not np.isnan(ma10[close_idx]) else 1.0
    feats['close_vs_ma20'] = close_bar.close / ma20[close_idx] if not np.isnan(ma20[close_idx]) else 1.0
    feats['close_vs_ma60'] = close_bar.close / ma60[close_idx] if not np.isnan(ma60[close_idx]) else 1.0
    feats['close_bar_body'] = (close_bar.close - close_bar.open) / close_bar.close
    feats['close_bar_amp'] = (close_bar.high - close_bar.low) / close_bar.close
    feats['close_bar_shadow_lower'] = (min(close_bar.close, close_bar.open) - close_bar.low) / close_bar.close
    feats['close_bar_shadow_upper'] = (close_bar.high - max(close_bar.close, close_bar.open)) / close_bar.close
    feats['close_vol_ratio'] = close_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    feats['close_vol_vs_limit'] = close_bar.vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
    feats['limit_to_close_ret'] = (close_bar.close - limit_bar.close) / limit_bar.close
    feats['ma5_vs_ma10'] = ma5[close_idx] / ma10[close_idx] if not np.isnan(ma5[close_idx]) and not np.isnan(ma10[close_idx]) else 1.0
    feats['ma10_vs_ma20'] = ma10[close_idx] / ma20[close_idx] if not np.isnan(ma10[close_idx]) and not np.isnan(ma20[close_idx]) else 1.0
    feats['ma20_vs_ma60'] = ma20[close_idx] / ma60[close_idx] if not np.isnan(ma20[close_idx]) and not np.isnan(ma60[close_idx]) else 1.0
    feats['is_cyb'] = 1.0 if code.startswith(('300', '301')) else 0.0
    feats['is_kcb'] = 1.0 if code.startswith(('688', '689')) else 0.0
    feats['ma_window'] = float(ma_window)
    return feats

# ============ 主程序 ============
def main():
    model_file = f'data/training/rolling_ma{MA_WINDOW}_model.pkl'
    with open(model_file, 'rb') as f:
        model_data = pickle.load(f)
        ma_model = model_data['model']
    print("[MODEL] Loaded MA10 model")

    cache_dir = Path('data/cache')
    files = list(cache_dir.glob('*_day.pkl.gz'))
    print(f"[DATA] Cache files: {len(files)}")

    ma_signals = []
    n_signals = []
    both_signals = []

    for fidx, p in enumerate(files):
        if fidx % 1000 == 0 and fidx > 0:
            print(f"  Processed {fidx} stocks, MA:{len(ma_signals)} N:{len(n_signals)} Both:{len(both_signals)}")
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        board = get_board(code)
        if board not in ('主板', '创业板', '科创板'):
            continue
        try:
            bars = load_bars(p)
        except Exception:
            continue
        n = len(bars)
        if n < MIN_HISTORY + max(HOLD_DAYS_MA, HOLD_DAYS_N) + 1:
            continue

        closes = np.array([b.close for b in bars], dtype=float)
        opens = np.array([b.open for b in bars], dtype=float)
        highs = np.array([b.high for b in bars], dtype=float)
        lows = np.array([b.low for b in bars], dtype=float)
        vols = np.array([b.vol for b in bars], dtype=float)
        amounts = np.array([b.amount for b in bars], dtype=float)
        dates = [b.dt.date() if hasattr(b.dt, 'date') else b.dt for b in bars]

        # Precompute MAs
        ma = compute_ma(closes, MA_WINDOW)
        ma5 = compute_ma(closes, 5)
        ma10 = compute_ma(closes, 10)
        ma20 = compute_ma(closes, 20)
        ma60 = compute_ma(closes, 60)

        # Precompute rolling 20-day average amount
        amt_ma20 = np.convolve(amounts, np.ones(20, dtype=float)/20, mode='valid')
        amt_ma20 = np.concatenate([np.full(19, np.nan), amt_ma20])

        # Find all limit-up indices
        limit_ups = []
        for i in range(1, n - 1):
            if is_limit_up(bars[i], bars[i-1].close, code):
                # Exclude consecutive limit-ups
                if i + 1 < n and is_limit_up(bars[i+1], bars[i].close, code):
                    continue
                limit_ups.append(i)

        # Fast scan: for each limit-up, check its possible signal days
        max_idx = n - max(HOLD_DAYS_MA, HOLD_DAYS_N) - 1
        checked_today = set()

        for li in limit_ups:
            # MA pullback window: li+1 to min(li+10, max_idx)
            for today_idx in range(li + 1, min(li + 11, max_idx)):
                if today_idx in checked_today:
                    continue
                d = dates[today_idx]
                if d.year != 2026:
                    continue
                if np.isnan(amt_ma20[today_idx]) or amt_ma20[today_idx] < MIN_AMOUNT:
                    continue
                if np.isnan(ma[today_idx]):
                    continue
                price_vs_ma = closes[today_idx] / ma[today_idx]
                if not (PRICE_VS_MA_LOW <= price_vs_ma <= PRICE_VS_MA_HIGH):
                    continue
                # Check if today is the closest MA touch day
                best_idx = None
                best_dist = float('inf')
                for ci in range(li + 1, min(li + 11, n)):
                    if np.isnan(ma[ci]):
                        continue
                    dist = abs(closes[ci] / ma[ci] - 1.0)
                    if dist < best_dist and PRICE_VS_MA_LOW <= closes[ci] / ma[ci] <= PRICE_VS_MA_HIGH:
                        best_dist = dist
                        best_idx = ci
                if best_idx != today_idx:
                    continue

                # MA signal confirmed - get score
                try:
                    feats = extract_features_ma(bars, li, today_idx, code, MA_WINDOW, ma, ma5, ma10, ma20, ma60)
                    X = np.array([[feats[k] for k in FEAT_NAMES]])
                    ma_score = float(ma_model.predict(X)[0])
                except Exception:
                    continue

                ret_ma = {
                    'hold_ret': (closes[today_idx + HOLD_DAYS_MA] - opens[today_idx + 1]) / opens[today_idx + 1],
                    'max_ret': (max(highs[today_idx + 1:today_idx + HOLD_DAYS_MA + 1]) - opens[today_idx + 1]) / opens[today_idx + 1],
                } if opens[today_idx + 1] > 0 else None

                # Check N-shape at same day
                is_n = False
                n_detail = None
                if today_idx >= 12:
                    start = max(0, today_idx - 24)
                    recent = bars[start:today_idx + 1]
                    # Find limit-up in recent (could be same li or earlier)
                    for ri in range(1, len(recent)):
                        if not is_limit_up(recent[ri], recent[ri-1].close, code):
                            continue
                        if ri < 3 or ri > 12:
                            continue
                        limit_bar = recent[ri]
                        if ri + 1 >= len(recent):
                            continue
                        if is_limit_up(recent[ri + 1], limit_bar.close, code):
                            continue
                        pullback_start = ri + 1
                        rebound_start = len(recent) - 3
                        if rebound_start <= pullback_start:
                            continue
                        pullback_bars = recent[pullback_start:rebound_start]
                        if len(pullback_bars) < 2:
                            continue
                        min_close = min(b.close for b in pullback_bars)
                        min_low = min(b.low for b in pullback_bars)
                        pullback_pct = (min_close - limit_bar.close) / limit_bar.close
                        if min_low < limit_bar.low * 0.985:
                            continue
                        if pullback_pct < -0.15 or pullback_pct > -0.005:
                            continue
                        last_bar = recent[-1]
                        if last_bar.close <= last_bar.open:
                            continue
                        body_pct = (last_bar.close - last_bar.open) / last_bar.open
                        if body_pct < 0.01:
                            continue
                        if last_bar.close < limit_bar.high * 0.995:
                            continue
                        is_n = True
                        n_detail = {'pullback_pct': pullback_pct, 'pullback_days': len(pullback_bars)}
                        break

                if ma_score >= MA_SCORE_THRESH and ret_ma:
                    sig = {
                        'code': code, 'date': str(d),
                        'type': 'MA', 'score': ma_score,
                        'hold_ret': ret_ma['hold_ret'], 'max_ret': ret_ma['max_ret'],
                    }
                    ma_signals.append(sig)
                    if is_n:
                        both_signals.append({**sig, 'type': 'BOTH'})

                checked_today.add(today_idx)

            # N-shape only check (days where MA didn't fire or MA score too low)
            # N-shape rebound day is the latest day in recent window
            for today_idx in range(li + 3, min(li + 13, max_idx)):
                if today_idx in checked_today:
                    continue
                d = dates[today_idx]
                if d.year != 2026:
                    continue
                if np.isnan(amt_ma20[today_idx]) or amt_ma20[today_idx] < MIN_AMOUNT:
                    continue

                start = max(0, today_idx - 24)
                recent = bars[start:today_idx + 1]
                # Check if this is an N-shape day relative to a limit-up in recent
                found_n = False
                for ri in range(1, len(recent)):
                    if not is_limit_up(recent[ri], recent[ri-1].close, code):
                        continue
                    if ri < 3 or ri > 12:
                        continue
                    limit_bar = recent[ri]
                    if ri + 1 >= len(recent):
                        continue
                    if is_limit_up(recent[ri + 1], limit_bar.close, code):
                        continue
                    pullback_start = ri + 1
                    rebound_start = len(recent) - 3
                    if rebound_start <= pullback_start:
                        continue
                    pullback_bars = recent[pullback_start:rebound_start]
                    if len(pullback_bars) < 2:
                        continue
                    min_close = min(b.close for b in pullback_bars)
                    min_low = min(b.low for b in pullback_bars)
                    pullback_pct = (min_close - limit_bar.close) / limit_bar.close
                    if min_low < limit_bar.low * 0.985:
                        continue
                    if pullback_pct < -0.15 or pullback_pct > -0.005:
                        continue
                    last_bar = recent[-1]
                    if last_bar.close <= last_bar.open:
                        continue
                    body_pct = (last_bar.close - last_bar.open) / last_bar.open
                    if body_pct < 0.01:
                        continue
                    if last_bar.close < limit_bar.high * 0.995:
                        continue
                    found_n = True
                    break

                if found_n:
                    ret_n = {
                        'hold_ret': (closes[today_idx + HOLD_DAYS_N] - opens[today_idx + 1]) / opens[today_idx + 1],
                        'max_ret': (max(highs[today_idx + 1:today_idx + HOLD_DAYS_N + 1]) - opens[today_idx + 1]) / opens[today_idx + 1],
                    } if opens[today_idx + 1] > 0 else None
                    if ret_n:
                        n_signals.append({
                            'code': code, 'date': str(d),
                            'type': 'N', 'score': 0,
                            'hold_ret': ret_n['hold_ret'], 'max_ret': ret_n['max_ret'],
                        })
                    checked_today.add(today_idx)

    print(f"\n{'='*80}")
    print("Dual-Model Backtest Results (2026 Rolling)")
    print(f"{'='*80}")

    def summarize(sigs, name):
        if not sigs:
            print(f"{name}: 0 signals")
            return 0, 0, 0, 0
        wins = sum(1 for s in sigs if s['hold_ret'] >= WIN_THRESH)
        wr = wins / len(sigs)
        avg_ret = np.mean([s['hold_ret'] for s in sigs])
        avg_max = np.mean([s['max_ret'] for s in sigs])
        med_ret = np.median([s['hold_ret'] for s in sigs])
        print(f"{name}: {len(sigs)} sigs | WR={wr:.1%} | AvgRet={avg_ret:+.2%} | MedRet={med_ret:+.2%} | AvgMax={avg_max:+.2%}")
        return len(sigs), wr, avg_ret, avg_max

    n_ma, wr_ma, _, _ = summarize(ma_signals, f"MA{MA_WINDOW} pullback (single)")
    n_n, wr_n, _, _ = summarize(n_signals, "N-shape reversal (single)")
    n_both, wr_both, _, _ = summarize(both_signals, "Both (MA + N overlap)")

    # Union: daily top2 from each model
    daily_ma = defaultdict(list)
    daily_n = defaultdict(list)
    for s in ma_signals:
        daily_ma[s['date']].append(s)
    for s in n_signals:
        daily_n[s['date']].append(s)

    all_dates = sorted(set(daily_ma.keys()) | set(daily_n.keys()))
    union_signals = []
    for d in all_dates:
        ma_sigs = sorted(daily_ma.get(d, []), key=lambda x: x['score'], reverse=True)[:2]
        n_sigs = daily_n.get(d, [])[:2]
        picked = set()
        for s in ma_sigs:
            picked.add(s['code'])
            union_signals.append(s)
        for s in n_sigs:
            if s['code'] not in picked:
                union_signals.append(s)
    n_union, wr_union, avg_union, _ = summarize(union_signals, "Union (daily MA top2 + N top2, dedup)")

    # Intersection: MA top2 filtered by N presence
    ma_filt = []
    for d in all_dates:
        for s in sorted(daily_ma.get(d, []), key=lambda x: x['score'], reverse=True)[:2]:
            n_codes = {x['code'] for x in daily_n.get(d, [])}
            if s['code'] in n_codes:
                ma_filt.append(s)
    n_filt, wr_filt, _, _ = summarize(ma_filt, "MA top2 filtered by N-shape (intersection)")

    if both_signals:
        print(f"\n{'='*80}")
        print("Top 20 overlap signals (by MA score)")
        print(f"{'='*80}")
        for s in sorted(both_signals, key=lambda x: x['score'], reverse=True)[:20]:
            print(f"  {s['code']} {s['date']} | score={s['score']:.4f} | hold_ret={s['hold_ret']:+.2%} | max_ret={s['max_ret']:+.2%}")

    result = {
        'ma_only': {'count': n_ma, 'wr': round(wr_ma, 4), 'signals': ma_signals},
        'n_only': {'count': n_n, 'wr': round(wr_n, 4), 'signals': n_signals},
        'both': {'count': n_both, 'wr': round(wr_both, 4), 'signals': both_signals},
        'union': {'count': n_union, 'wr': round(wr_union, 4), 'avg_ret': round(avg_union, 4), 'signals': union_signals},
        'ma_filtered_by_n': {'count': n_filt, 'wr': round(wr_filt, 4), 'signals': ma_filt},
    }
    Path('signals').mkdir(exist_ok=True)
    with open('signals/dual_model_backtest.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVE] signals/dual_model_backtest.json")

if __name__ == '__main__':
    main()
