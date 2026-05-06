# -*- coding: utf-8 -*-
"""
回测: A类 TOP N + B类 TOP M (次日确认后取前M)
寻找最优的N/M组合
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
    if not signals: return {'n': 0, 'wr': 0, 'succ_5d': 0, 'fail_5d': 0, 'exp': 0}
    n = len(signals)
    success = [s for s in signals if s['is_success']]
    fail = [s for s in signals if not s['is_success']]
    wr = len(success) / n
    avg_succ_5d = np.mean([s['max_ret_5d'] for s in success]) if success else 0
    avg_fail_5d = np.mean([s['max_ret_5d'] for s in fail]) if fail else 0
    exp = wr * avg_succ_5d - (1 - wr) * abs(avg_fail_5d)
    return {'n': n, 'wr': wr, 'succ_5d': avg_succ_5d, 'fail_5d': avg_fail_5d, 'exp': exp}

# 测试不同组合
print("\n" + "="*90)
print("A类 TOP N + B类 TOP M 回测对比 (A类>=0.65, B类确认后取前M)")
print("="*90)
print(f"{'方案':<12} {'A类数':>6} {'A胜率':>8} {'A期望':>8} {'B类数':>6} {'B胜率':>8} {'B期望':>8} {'合计数':>6} {'合计胜率':>8} {'合计期望':>8}")
print("-"*90)

results = []

for a_n in [1, 2, 3, 4, 5]:
    for b_m in [0, 1, 2, 3, 4, 5]:
        all_a = []; all_b = []
        
        for date, signals in sorted(daily_signals.items()):
            # A类: score>=0.65, 取TOP a_n
            a_candidates = [s for s in signals if s['score'] >= 0.65]
            a_candidates.sort(key=lambda x: x['score'], reverse=True)
            for cand in a_candidates[:a_n]:
                all_a.append(calc_return(cand))
            
            # B类: 0.30<=score<0.65, 确认条件后取TOP b_m
            b_candidates = [s for s in signals if 0.30 <= s['score'] < 0.65]
            b_confirmed = [s for s in b_candidates if s['is_yang'] and s['vol_ratio'] >= 1.5 and s['day_ret'] >= 0.03]
            b_confirmed.sort(key=lambda x: x['score'], reverse=True)
            for cand in b_confirmed[:b_m]:
                all_b.append(calc_return(cand))
        
        r_a = eval_signals(all_a)
        r_b = eval_signals(all_b)
        r_total = eval_signals(all_a + all_b)
        
        label = f"A{a_n}B{b_m}"
        print(f"{label:<12} {r_a['n']:>6} {r_a['wr']:>7.1%} {r_a['exp']:>7.1%} "
              f"{r_b['n']:>6} {r_b['wr']:>7.1%} {r_b['exp']:>7.1%} "
              f"{r_total['n']:>6} {r_total['wr']:>7.1%} {r_total['exp']:>7.1%}")
        
        results.append({
            'label': label, 'a_n': a_n, 'b_m': b_m,
            'a_n_sig': r_a['n'], 'a_wr': r_a['wr'], 'a_exp': r_a['exp'],
            'b_n_sig': r_b['n'], 'b_wr': r_b['wr'], 'b_exp': r_b['exp'],
            'total_n': r_total['n'], 'total_wr': r_total['wr'], 'total_exp': r_total['exp'],
        })

# 找出最优方案
print("\n" + "="*90)
print("按合计期望收益排序 (TOP 10)")
print("="*90)
results.sort(key=lambda x: x['total_exp'], reverse=True)
for i, r in enumerate(results[:10], 1):
    print(f"{i}. {r['label']}: 合计{r['total_n']}sig, 胜率{r['total_wr']:.1%}, 期望{r['total_exp']:.1%} "
          f"(A:{r['a_n_sig']}@{r['a_wr']:.1%} + B:{r['b_n_sig']}@{r['b_wr']:.1%})")

# 按日均信号数<=5筛选
print("\n" + "="*90)
print("日均信号数<=3的方案中按期望排序")
print("="*90)
filtered = [r for r in results if r['total_n'] / 66 <= 3]
for i, r in enumerate(filtered[:10], 1):
    daily_avg = r['total_n'] / 66
    print(f"{i}. {r['label']}: 日均{daily_avg:.1f}sig, 合计{r['total_n']}sig, 胜率{r['total_wr']:.1%}, 期望{r['total_exp']:.1%}")

# 推荐方案
print("\n" + "="*90)
print("推荐方案分析")
print("="*90)

# 找A类-only最优
best_a_only = max([r for r in results if r['b_m'] == 0], key=lambda x: x['total_exp'])
print(f"\n【只做A类】最优: {best_a_only['label']}")
print(f"  信号数: {best_a_only['total_n']}, 胜率: {best_a_only['total_wr']:.1%}, 期望: {best_a_only['total_exp']:.1%}")

# 找A+B综合最优（日均<=3只）
best_combined = max([r for r in results if r['total_n'] / 66 <= 3], key=lambda x: x['total_exp'])
print(f"\n【A+B综合】最优(<=10sig): {best_combined['label']}")
print(f"  信号数: {best_combined['total_n']}, 胜率: {best_combined['total_wr']:.1%}, 期望: {best_combined['total_exp']:.1%}")

# 找A+B综合最优（不限数量）
best_overall = max(results, key=lambda x: x['total_exp'])
print(f"\n【A+B综合】最优(不限): {best_overall['label']}")
print(f"  信号数: {best_overall['total_n']}, 胜率: {best_overall['total_wr']:.1%}, 期望: {best_overall['total_exp']:.1%}")
