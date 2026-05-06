# -*- coding: utf-8 -*-
"""
Step 2: MA10 TOP 2 vs MA13 TOP 2 完整回测对比
"""
import sys, gzip, pickle, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from data.tdx_parser import Bar

def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)

def compute_ma(closes, window):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma

def get_board(code):
    if code.startswith(('300', '301')): return '创业板'
    if code.startswith(('688', '689')): return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')): return '主板'
    return '其他'

def is_limit_up(bar, prev_close, code):
    if prev_close <= 0: return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13: return False
    return ret >= threshold

def extract_features(bars, limit_idx, close_idx, code, ma_window):
    closes = [b.close for b in bars]
    vols = [b.vol for b in bars]
    ma = compute_ma(closes, ma_window)
    ma5 = compute_ma(closes, 5)
    ma10 = compute_ma(closes, 10)
    ma20 = compute_ma(closes, 20)
    ma60 = compute_ma(closes, 60)
    limit_bar = bars[limit_idx]
    close_bar = bars[close_idx]
    
    feats = {}
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx-1].close) / bars[limit_idx-1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
    feats['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0
    
    avg_vol_pre5 = np.mean(vols[limit_idx-5:limit_idx]) if limit_idx >= 5 else vols[limit_idx]
    feats['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    
    pullback_bars = bars[limit_idx+1:close_idx+1]
    pullback_vols = [b.vol for b in pullback_bars]
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
    
    pullback_closes = [b.close for b in pullback_bars]
    if len(pullback_closes) > 1:
        max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] for j in range(1, len(pullback_closes)))
    else: max_daily_drop = 0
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


FEAT_NAMES = [
    'limit_ret', 'limit_vs_ma5', 'limit_vs_ma10', 'limit_vs_ma20', 'limit_vs_ma60',
    'limit_vol_ratio', 'pullback_days', 'pullback_depth', 'max_daily_drop', 'yin_ratio',
    'pullback_vol_ratio', 'close_vs_maX', 'limit_vs_maX', 'close_vs_ma5', 'close_vs_ma10',
    'close_vs_ma20', 'close_vs_ma60', 'close_bar_body', 'close_bar_amp',
    'close_bar_shadow_lower', 'close_bar_shadow_upper', 'close_vol_ratio',
    'close_vol_vs_limit', 'limit_to_close_ret', 'ma5_vs_ma10', 'ma10_vs_ma20',
    'ma20_vs_ma60', 'is_cyb', 'is_kcb', 'ma_window'
]

# 加载模型
with open('data/training/rolling_ma10_model.pkl', 'rb') as f:
    ma10_model_data = pickle.load(f)
ma10_model = ma10_model_data['model']

with open('data/training/limit_up_ma13_fullmarket_ranker.pkl', 'rb') as f:
    ma13_model_data = pickle.load(f)
ma13_model = ma13_model_data['model']
ma13_feat_names = ma13_model_data['feature_names']

cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))
all_codes = []
for p in day_files:
    code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
    board = get_board(code)
    if board in ('主板', '创业板', '科创板'):
        all_codes.append((code, p, board))

print(f"扫描股票数: {len(all_codes)}")

# 收集两种信号
daily_ma10 = defaultdict(list)
daily_ma13 = defaultdict(list)

for idx, (code, df, board) in enumerate(all_codes):
    if idx % 1000 == 0 and idx > 0:
        print(f"  已扫描 {idx} 只...")
    try:
        bars = load_bars(df)
        if len(bars) < 80: continue
        recent_amount = [b.amount for b in bars[-20:]]
        avg_amount = sum(recent_amount) / len(recent_amount)
        if avg_amount < 30_000_000: continue
        
        closes = [b.close for b in bars]
        ma10 = compute_ma(closes, 10)
        ma13 = compute_ma(closes, 13)
        
        for li in range(20, len(bars) - 6):
            limit_bar = bars[li]
            limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
            if limit_date.year != 2026: continue
            
            prev_close = bars[li-1].close
            if not is_limit_up(limit_bar, prev_close, code): continue
            if li + 1 >= len(bars): continue
            if is_limit_up(bars[li+1], limit_bar.close, code): continue
            
            # MA10
            best_idx10 = None; best_dist10 = float('inf')
            for ci in range(li + 1, min(li + 11, len(bars) - 5)):
                if np.isnan(ma10[ci]): continue
                price_vs_ma = closes[ci] / ma10[ci]
                if not (0.93 <= price_vs_ma <= 1.07): continue
                dist = abs(price_vs_ma - 1.0)
                if dist < best_dist10:
                    best_dist10 = dist; best_idx10 = ci
            
            if best_idx10 is not None:
                buy_idx = best_idx10 + 1
                if buy_idx < len(bars):
                    buy_price = bars[buy_idx].open
                    future_bars = bars[buy_idx+1:buy_idx+6]
                    if len(future_bars) >= 5:
                        max_ret_5d = max(b.high for b in future_bars) / buy_price - 1
                        ret_3d_close = bars[buy_idx+3].close / buy_price - 1
                        is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
                        
                        feats = extract_features(bars, li, best_idx10, code, 10)
                        X = np.array([[feats[k] for k in FEAT_NAMES]])
                        score = float(ma10_model.predict(X)[0])
                        
                        ma_date = bars[best_idx10].dt.date() if hasattr(bars[best_idx10].dt, 'date') else bars[best_idx10].dt
                        daily_ma10[str(ma_date)].append({'score': score, 'is_success': is_success, 'max_ret_5d': max_ret_5d})
            
            # MA13
            best_idx13 = None; best_dist13 = float('inf')
            for ci in range(li + 1, min(li + 11, len(bars) - 5)):
                if np.isnan(ma13[ci]): continue
                price_vs_ma = closes[ci] / ma13[ci]
                if not (0.93 <= price_vs_ma <= 1.07): continue
                dist = abs(price_vs_ma - 1.0)
                if dist < best_dist13:
                    best_dist13 = dist; best_idx13 = ci
            
            if best_idx13 is not None:
                buy_idx = best_idx13 + 1
                if buy_idx < len(bars):
                    buy_price = bars[buy_idx].open
                    future_bars = bars[buy_idx+1:buy_idx+6]
                    if len(future_bars) >= 5:
                        max_ret_5d = max(b.high for b in future_bars) / buy_price - 1
                        ret_3d_close = bars[buy_idx+3].close / buy_price - 1
                        is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
                        
                        # MA13用旧特征（需要特定特征名）
                        def extract_ma13_features(bars, limit_idx, close_idx, code):
                            closes = [b.close for b in bars]
                            vols = [b.vol for b in bars]
                            ma5 = compute_ma(closes, 5); ma10 = compute_ma(closes, 10)
                            ma13 = compute_ma(closes, 13); ma20 = compute_ma(closes, 20); ma60 = compute_ma(closes, 60)
                            limit_bar = bars[limit_idx]; close_bar = bars[close_idx]
                            
                            f = {}
                            f['limit_ret'] = (limit_bar.close - bars[limit_idx-1].close) / bars[limit_idx-1].close
                            f['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
                            f['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
                            f['limit_vs_ma13'] = limit_bar.close / ma13[limit_idx] if not np.isnan(ma13[limit_idx]) else 1.0
                            f['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
                            f['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0
                            
                            avg_vol_pre5 = np.mean(vols[limit_idx-5:limit_idx]) if limit_idx >= 5 else vols[limit_idx]
                            f['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
                            
                            pullback_bars = bars[limit_idx+1:close_idx+1]
                            pullback_vols = [b.vol for b in pullback_bars]
                            f['pullback_days'] = close_idx - limit_idx
                            f['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
                            
                            pullback_closes = [b.close for b in pullback_bars]
                            if len(pullback_closes) > 1:
                                max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] for j in range(1, len(pullback_closes)))
                            else: max_daily_drop = 0
                            f['max_daily_drop'] = max_daily_drop
                            
                            yin_count = sum(1 for b in pullback_bars if b.close < b.open)
                            f['yin_ratio'] = yin_count / len(pullback_bars) if pullback_bars else 0
                            
                            avg_pullback_vol = np.mean(pullback_vols) if pullback_vols else limit_bar.vol
                            f['pullback_vol_ratio'] = avg_pullback_vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
                            
                            f['close_vs_ma5'] = close_bar.close / ma5[close_idx] if not np.isnan(ma5[close_idx]) else 1.0
                            f['close_vs_ma10'] = close_bar.close / ma10[close_idx] if not np.isnan(ma10[close_idx]) else 1.0
                            f['close_vs_ma13'] = close_bar.close / ma13[close_idx] if not np.isnan(ma13[close_idx]) else 1.0
                            f['close_vs_ma20'] = close_bar.close / ma20[close_idx] if not np.isnan(ma20[close_idx]) else 1.0
                            f['close_vs_ma60'] = close_bar.close / ma60[close_idx] if not np.isnan(ma60[close_idx]) else 1.0
                            
                            f['close_bar_body'] = (close_bar.close - close_bar.open) / close_bar.close
                            f['close_bar_amp'] = (close_bar.high - close_bar.low) / close_bar.close
                            f['close_bar_shadow_lower'] = (min(close_bar.close, close_bar.open) - close_bar.low) / close_bar.close
                            f['close_bar_shadow_upper'] = (close_bar.high - max(close_bar.close, close_bar.open)) / close_bar.close
                            
                            f['close_vol_ratio'] = close_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
                            f['close_vol_vs_limit'] = close_bar.vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
                            f['limit_to_close_ret'] = (close_bar.close - limit_bar.close) / limit_bar.close
                            
                            f['ma5_vs_ma10'] = ma5[close_idx] / ma10[close_idx] if not np.isnan(ma5[close_idx]) and not np.isnan(ma10[close_idx]) else 1.0
                            f['ma10_vs_ma20'] = ma10[close_idx] / ma20[close_idx] if not np.isnan(ma10[close_idx]) and not np.isnan(ma20[close_idx]) else 1.0
                            f['ma20_vs_ma60'] = ma20[close_idx] / ma60[close_idx] if not np.isnan(ma20[close_idx]) and not np.isnan(ma60[close_idx]) else 1.0
                            
                            f['is_cyb'] = 1.0 if code.startswith(('300', '301')) else 0.0
                            f['is_kcb'] = 1.0 if code.startswith(('688', '689')) else 0.0
                            return f
                        
                        feats13 = extract_ma13_features(bars, li, best_idx13, code)
                        X13 = np.array([[feats13[k] for k in ma13_feat_names]])
                        score = float(ma13_model.predict(X13)[0])
                        
                        ma_date = bars[best_idx13].dt.date() if hasattr(bars[best_idx13].dt, 'date') else bars[best_idx13].dt
                        daily_ma13[str(ma_date)].append({'score': score, 'is_success': is_success, 'max_ret_5d': max_ret_5d})
    except Exception:
        pass

print(f"\nMA10总信号日: {len(daily_ma10)}, MA13总信号日: {len(daily_ma13)}")

# 回测函数
def backtest_top_n(daily_signals, thresh, n):
    all_selected = []
    for date, signals in sorted(daily_signals.items()):
        candidates = [s for s in signals if s['score'] >= thresh]
        candidates.sort(key=lambda x: x['score'], reverse=True)
        for s in candidates[:n]:
            all_selected.append(s)
    
    if not all_selected:
        return {'n': 0, 'wr': 0, 'exp': 0, 'succ_5d': 0, 'fail_5d': 0}
    
    success = [s for s in all_selected if s['is_success']]
    fail = [s for s in all_selected if not s['is_success']]
    wr = len(success) / len(all_selected)
    avg_succ = np.mean([s['max_ret_5d'] for s in success]) if success else 0
    avg_fail = np.mean([s['max_ret_5d'] for s in fail]) if fail else 0
    exp = wr * avg_succ - (1 - wr) * abs(avg_fail)
    return {'n': len(all_selected), 'wr': wr, 'exp': exp, 'succ_5d': avg_succ, 'fail_5d': avg_fail}

print("\n" + "="*80)
print("MA10 TOP 2 vs MA13 TOP 2 回测对比")
print("="*80)

print(f"\n{'方案':<20} {'信号数':>6} {'胜率':>8} {'成功5天':>10} {'失败5天':>10} {'期望':>8}")
print("-"*80)

for ma_name, daily_sigs in [('MA10', daily_ma10), ('MA13', daily_ma13)]:
    for thresh in [0.50, 0.60, 0.70, 0.80]:
        r = backtest_top_n(daily_sigs, thresh, 2)
        if r['n'] > 0:
            print(f"{ma_name} TOP2 >={thresh:.2f}  {r['n']:>6} {r['wr']:>7.1%} {r['succ_5d']:>9.1%} {r['fail_5d']:>9.1%} {r['exp']:>7.1%}")

# 最优对比
print("\n" + "="*80)
print("最优方案对比")
print("="*80)

best_ma10 = None
best_ma13 = None
for thresh in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
    r10 = backtest_top_n(daily_ma10, thresh, 2)
    r13 = backtest_top_n(daily_ma13, thresh, 2)
    if best_ma10 is None or r10['exp'] > best_ma10['exp']:
        best_ma10 = {**r10, 'thresh': thresh}
    if best_ma13 is None or r13['exp'] > best_ma13['exp']:
        best_ma13 = {**r13, 'thresh': thresh}

print(f"\nMA10 最优: score>={best_ma10['thresh']:.2f}, {best_ma10['n']}sig, WR={best_ma10['wr']:.1%}, EXP={best_ma10['exp']:.1%}")
print(f"MA13 最优: score>={best_ma13['thresh']:.2f}, {best_ma13['n']}sig, WR={best_ma13['wr']:.1%}, EXP={best_ma13['exp']:.1%}")

if best_ma10['exp'] > best_ma13['exp']:
    print(f"\n★ MA10 领先 MA13: +{best_ma10['exp'] - best_ma13['exp']:.1%} 期望收益")
else:
    print(f"\n★ MA13 领先 MA10: +{best_ma13['exp'] - best_ma10['exp']:.1%} 期望收益")
