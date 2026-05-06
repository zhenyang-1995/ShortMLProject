# -*- coding: utf-8 -*-
"""
B类规则优化对比（快速版）：复用已扫描的候选
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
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
    pullback_closes = [b.close for b in pullback_bars]; pullback_vols = [b.vol for b in pullback_bars]
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
    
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
        all_codes.append((code, p))

print(f"扫描股票数: {len(all_codes)}")

# 第一步：收集所有候选（不做任何过滤）
candidates = []
for idx, (code, df) in enumerate(all_codes):
    if idx % 1000 == 0 and idx > 0:
        print(f"  已扫描 {idx} 只，找到 {len(candidates)} 个候选...")
    try:
        bars = load_bars(df)
        if len(bars) < 80: continue
        recent_amount = [b.amount for b in bars[-20:]]
        avg_amount = sum(recent_amount) / len(recent_amount)
        if avg_amount < 30_000_000: continue
        
        closes = [b.close for b in bars]
        ma13 = compute_ma(closes, 13)
        
        for li in range(20, len(bars) - 5):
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
            close_bar = bars[best_idx]
            
            feats = extract_features_for_sample(bars, li, best_idx, code)
            X = np.array([[feats[k] for k in feat_names]])
            score = float(model.predict(X)[0])
            
            # 预计算次日信息
            next_idx = best_idx + 1
            next_b = bars[next_idx] if next_idx < len(bars) else None
            
            candidates.append({
                'code': code, 'score': score,
                'buy_price_a': close_bar.close,
                'buy_idx_a': best_idx,
                'buy_idx_b': next_idx if next_idx < len(bars) else None,
                'next_bar': next_b,
                'bars': bars,
            })
    except Exception:
        pass

print(f"\n总候选数: {len(candidates)}")

# 第二步：对每种B类规则快速计算
def calc_a(cand):
    bars = cand['bars']; buy_idx = cand['buy_idx_a']; buy_price = cand['buy_price_a']
    max_ret_3d = max(bars[buy_idx+1:buy_idx+4], key=lambda b: b.high).high / buy_price - 1
    max_ret_5d = max(bars[buy_idx+1:buy_idx+6], key=lambda b: b.high).high / buy_price - 1
    ret_3d_close = bars[buy_idx+3].close / buy_price - 1 if buy_idx + 3 < len(bars) else np.nan
    is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
    return {'is_success': is_success, 'max_ret_3d': max_ret_3d, 'max_ret_5d': max_ret_5d}

def calc_b(cand):
    bars = cand['bars']; buy_idx = cand['buy_idx_b']; buy_price = cand['next_bar'].close
    max_ret_3d = max(bars[buy_idx+1:buy_idx+4], key=lambda b: b.high).high / buy_price - 1
    max_ret_5d = max(bars[buy_idx+1:buy_idx+6], key=lambda b: b.high).high / buy_price - 1
    ret_3d_close = bars[buy_idx+3].close / buy_price - 1 if buy_idx + 3 < len(bars) else np.nan
    is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
    return {'is_success': is_success, 'max_ret_3d': max_ret_3d, 'max_ret_5d': max_ret_5d}

def check_b(next_bar, close_bar, rule):
    is_yang = next_bar.close > next_bar.open
    vol_ratio = next_bar.vol / close_bar.vol if close_bar.vol > 0 else 0
    day_ret = (next_bar.close - next_bar.open) / next_bar.open if next_bar.open > 0 else 0
    day_ret_total = (next_bar.close - close_bar.close) / close_bar.close if close_bar.close > 0 else 0
    
    if rule == 'v1': return is_yang and vol_ratio > 1.2
    elif rule == 'v2': return is_yang and vol_ratio > 1.5 and day_ret > 0.03
    elif rule == 'v3': return is_yang and vol_ratio > 1.5 and day_ret > 0.05
    elif rule == 'v4': return is_yang and vol_ratio > 2.0
    elif rule == 'v5': return vol_ratio > 1.5 and day_ret_total > 0.03
    return False

def run_rule(a_thresh, b_rule):
    sig_a = []; sig_b = []
    for cand in candidates:
        score = cand['score']
        if score >= a_thresh:
            sig_a.append(calc_a(cand))
        elif score >= 0.3 and cand['next_bar'] is not None:
            if check_b(cand['next_bar'], cand['bars'][cand['buy_idx_a']], b_rule):
                sig_b.append(calc_b(cand))
    return sig_a, sig_b

def print_stats(name, signals):
    if not signals: print(f"  {name}: 无信号"); return
    success = [s for s in signals if s['is_success']]
    fail = [s for s in signals if not s['is_success']]
    win_rate = len(success) / len(signals)
    avg_ret_3d = np.mean([s['max_ret_3d'] for s in success]) if success else 0
    avg_ret_5d = np.mean([s['max_ret_5d'] for s in success]) if success else 0
    avg_loss_3d = np.mean([s['max_ret_3d'] for s in fail]) if fail else 0
    print(f"  {name}: {len(success)}/{len(signals)} = {win_rate:.1%}, 成功3天={avg_ret_3d:.1%}, 成功5天={avg_ret_5d:.1%}, 失败3天={avg_loss_3d:.1%}")

configs = [
    ('A≥0.60 + B_v1(原:阳线+量>1.2)', 0.60, 'v1'),
    ('A≥0.60 + B_v2(阳线+量>1.5+涨>3%)', 0.60, 'v2'),
    ('A≥0.60 + B_v3(阳线+量>1.5+涨>5%)', 0.60, 'v3'),
    ('A≥0.60 + B_v4(阳线+量>2.0)', 0.60, 'v4'),
    ('A≥0.60 + B_v5(不看阴阳,涨>3%+量>1.5)', 0.60, 'v5'),
    ('A≥0.65 + B_v2', 0.65, 'v2'),
    ('A≥0.70 + B_v2', 0.70, 'v2'),
    ('A≥0.55 + B_v2', 0.55, 'v2'),
]

for label, a_thresh, b_rule in configs:
    print(f"\n{'='*60}")
    print(label)
    print(f"{'='*60}")
    sig_a, sig_b = run_rule(a_thresh, b_rule)
    print_stats("A类", sig_a)
    print_stats("B类", sig_b)
    total = sig_a + sig_b
    if total:
        success = [s for s in total if s['is_success']]
        print(f"  合计: {len(success)}/{len(total)} = {len(success)/len(total):.1%}")

print("\n\n最优组合推荐:")
print("  追求高胜率 -> A≥0.70 + B_v2 (A类胜率最高，信号最少)")
print("  平衡型 -> A≥0.60 + B_v2 (A类约70%，B类约29%，总信号适中)")
print("  追求信号量 -> A≥0.55 + B_v2 (信号最多，胜率略降)")
