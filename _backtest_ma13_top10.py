# -*- coding: utf-8 -*-
"""
回测验证: A类 TOP 10 + score>=0.65, B类 盘中追入
"""
import sys, gzip, pickle, json, warnings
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

def extract_features_for_sample(bars, limit_idx, close_idx, code):
    closes = [b.close for b in bars]
    vols = [b.vol for b in bars]
    ma5 = compute_ma(closes, 5); ma10 = compute_ma(closes, 10); ma13 = compute_ma(closes, 13)
    ma20 = compute_ma(closes, 20); ma60 = compute_ma(closes, 60)
    limit_bar = bars[limit_idx]; close_bar = bars[close_idx]
    
    feats = {}
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx-1].close) / bars[limit_idx-1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma13'] = limit_bar.close / ma13[limit_idx] if not np.isnan(ma13[limit_idx]) else 1.0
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
    
    feats['close_vs_ma5'] = close_bar.close / ma5[close_idx] if not np.isnan(ma5[close_idx]) else 1.0
    feats['close_vs_ma10'] = close_bar.close / ma10[close_idx] if not np.isnan(ma10[close_idx]) else 1.0
    feats['close_vs_ma13'] = close_bar.close / ma13[close_idx] if not np.isnan(ma13[close_idx]) else 1.0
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
    return feats


# 加载模型
with open('data/training/limit_up_ma13_fullmarket_ranker.pkl', 'rb') as f:
    model_data = pickle.load(f)
model = model_data['model']
feat_names = model_data['feature_names']

cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))
all_codes = []
for p in day_files:
    code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
    board = get_board(code)
    if board in ('主板', '创业板', '科创板'):
        all_codes.append((code, p, board))

print(f"扫描股票数: {len(all_codes)}")

# 按日期收集信号
daily_signals = defaultdict(list)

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
        ma13 = compute_ma(closes, 13)
        
        for li in range(20, len(bars) - 6):
            limit_bar = bars[li]
            limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
            if limit_date.year != 2026: continue
            
            prev_close = bars[li-1].close
            if not is_limit_up(limit_bar, prev_close, code): continue
            if li + 1 >= len(bars): continue
            next_bar = bars[li + 1]
            if is_limit_up(next_bar, limit_bar.close, code): continue
            
            best_idx = None; best_dist = float('inf')
            for ci in range(li + 1, min(li + 11, len(bars) - 5)):
                if np.isnan(ma13[ci]): continue
                price_vs_ma13 = closes[ci] / ma13[ci]
                if not (0.93 <= price_vs_ma13 <= 1.07): continue
                dist = abs(price_vs_ma13 - 1.0)
                if dist < best_dist:
                    best_dist = dist; best_idx = ci
            
            if best_idx is None: continue
            
            buy_idx = best_idx + 1
            if buy_idx >= len(bars):
                continue
            
            close_bar = bars[best_idx]
            buy_bar = bars[buy_idx]
            
            feats = extract_features_for_sample(bars, li, best_idx, code)
            X = np.array([[feats[k] for k in feat_names]])
            score = float(model.predict(X)[0])
            
            gap_up = (buy_bar.open - close_bar.close) / close_bar.close if close_bar.close > 0 else 0
            is_yang = buy_bar.close > buy_bar.open
            vol_ratio = buy_bar.vol / close_bar.vol if close_bar.vol > 0 else 0
            day_ret = (buy_bar.close - buy_bar.open) / buy_bar.open if buy_bar.open > 0 else 0
            
            ma13_date = bars[best_idx].dt.date() if hasattr(bars[best_idx].dt, 'date') else bars[best_idx].dt
            
            daily_signals[str(ma13_date)].append({
                'code': code, 'score': score,
                'buy_price': buy_bar.open,
                'bars': bars, 'buy_idx': buy_idx,
                'gap_up': gap_up, 'is_yang': is_yang,
                'vol_ratio': vol_ratio, 'day_ret': day_ret,
            })
    except Exception:
        pass

print(f"\n总MA13日数: {len(daily_signals)}")

# 回测函数
def calc_return(cand):
    bars = cand['bars']; buy_idx = cand['buy_idx']; buy_price = cand['buy_price']
    max_ret_3d = max(bars[buy_idx+1:buy_idx+4], key=lambda b: b.high).high / buy_price - 1
    max_ret_5d = max(bars[buy_idx+1:buy_idx+6], key=lambda b: b.high).high / buy_price - 1
    ret_3d_close = bars[buy_idx+3].close / buy_price - 1 if buy_idx + 3 < len(bars) else np.nan
    is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
    return {
        'is_success': is_success, 'max_ret_3d': max_ret_3d, 'max_ret_5d': max_ret_5d,
        'ret_3d_close': ret_3d_close, 'score': cand['score'],
    }

def eval_signals(signals):
    if not signals: return None
    n = len(signals)
    success = [s for s in signals if s['is_success']]
    fail = [s for s in signals if not s['is_success']]
    wr = len(success) / n
    avg_succ_3d = np.mean([s['max_ret_3d'] for s in success]) if success else 0
    avg_succ_5d = np.mean([s['max_ret_5d'] for s in success]) if success else 0
    avg_fail_3d = np.mean([s['max_ret_3d'] for s in fail]) if fail else 0
    avg_fail_5d = np.mean([s['max_ret_5d'] for s in fail]) if fail else 0
    return {
        'n': n, 'wr': wr,
        'succ_3d': avg_succ_3d, 'succ_5d': avg_succ_5d,
        'fail_3d': avg_fail_3d, 'fail_5d': avg_fail_5d,
    }

# 策略1: A类 TOP 10 + score>=0.65, B类 原条件
all_a = []; all_b = []

for date, signals in sorted(daily_signals.items()):
    # A类: score>=0.65, 取TOP 10
    a_candidates = [s for s in signals if s['score'] >= 0.65]
    a_candidates.sort(key=lambda x: x['score'], reverse=True)
    a_top10 = a_candidates[:10]
    
    # B类: 0.30<=score<0.65, 次日阳线+量>=1.5x+涨>=3%
    b_candidates = [s for s in signals if 0.30 <= s['score'] < 0.65]
    
    for cand in a_top10:
        all_a.append(calc_return(cand))
    
    for cand in b_candidates:
        if cand['is_yang'] and cand['vol_ratio'] >= 1.5 and cand['day_ret'] >= 0.03:
            all_b.append(calc_return(cand))

print("\n" + "="*70)
print("策略回测: A类 TOP 10 + score>=0.65, B类 盘中追入")
print("="*70)

r_a = eval_signals(all_a)
r_b = eval_signals(all_b)

if r_a:
    print(f"\nA类: {r_a['n']}sig, WR={r_a['wr']:.1%}, succ5d={r_a['succ_5d']:.1%}, fail5d={r_a['fail_5d']:.1%}")
if r_b:
    print(f"B类: {r_b['n']}sig, WR={r_b['wr']:.1%}, succ5d={r_b['succ_5d']:.1%}, fail5d={r_b['fail_5d']:.1%}")

total = all_a + all_b
r_total = eval_signals(total)
if r_total:
    exp = r_total['wr'] * r_total['succ_5d'] - (1 - r_total['wr']) * abs(r_total['fail_5d'])
    print(f"\n合计: {r_total['n']}sig, WR={r_total['wr']:.1%}, succ5d={r_total['succ_5d']:.1%}, fail5d={r_total['fail_5d']:.1%}")
    print(f"期望5天收益: {exp:.1%}")

# 对比原策略
print("\n" + "="*70)
print("对比: 原策略 A>=0.60 无条件")
print("="*70)

all_a_old = []; all_b_old = []
for date, signals in sorted(daily_signals.items()):
    for cand in signals:
        if cand['score'] >= 0.60:
            all_a_old.append(calc_return(cand))
        elif cand['score'] >= 0.30:
            if cand['is_yang'] and cand['vol_ratio'] >= 1.5 and cand['day_ret'] >= 0.03:
                all_b_old.append(calc_return(cand))

r_a_old = eval_signals(all_a_old)
r_b_old = eval_signals(all_b_old)
if r_a_old:
    print(f"A类(旧): {r_a_old['n']}sig, WR={r_a_old['wr']:.1%}")
if r_b_old:
    print(f"B类(旧): {r_b_old['n']}sig, WR={r_b_old['wr']:.1%}")
r_total_old = eval_signals(all_a_old + all_b_old)
if r_total_old:
    print(f"合计(旧): {r_total_old['n']}sig, WR={r_total_old['wr']:.1%}")

# 对比纯TOP10
print("\n" + "="*70)
print("对比: 纯TOP 10 (不限最低分)")
print("="*70)

all_a_top10 = []; all_b_top10 = []
for date, signals in sorted(daily_signals.items()):
    a_candidates = [s for s in signals if s['score'] >= 0.30]
    a_candidates.sort(key=lambda x: x['score'], reverse=True)
    for cand in a_candidates[:10]:
        all_a_top10.append(calc_return(cand))
    
    b_candidates = [s for s in signals if 0.30 <= s['score'] < 0.60]
    for cand in b_candidates:
        if cand['is_yang'] and cand['vol_ratio'] >= 1.5 and cand['day_ret'] >= 0.03:
            all_b_top10.append(calc_return(cand))

r_a_top10 = eval_signals(all_a_top10)
r_total_top10 = eval_signals(all_a_top10 + all_b_top10)
if r_a_top10:
    print(f"A类(纯TOP10): {r_a_top10['n']}sig, WR={r_a_top10['wr']:.1%}")
if r_total_top10:
    print(f"合计(纯TOP10): {r_total_top10['n']}sig, WR={r_total_top10['wr']:.1%}")
