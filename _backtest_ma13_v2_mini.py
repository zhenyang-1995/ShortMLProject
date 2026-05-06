# -*- coding: utf-8 -*-
"""
迷你回测：只测试5只股票，检查信号生成
"""
import sys, gzip, pickle, numpy as np
from pathlib import Path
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

def is_limit_up(bar, prev_close, code):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold

def extract_features_for_sample(bars, limit_idx, close_idx, code):
    closes = [b.close for b in bars]
    vols = [b.vol for b in bars]
    ma5 = compute_ma(closes, 5)
    ma10 = compute_ma(closes, 10)
    ma13 = compute_ma(closes, 13)
    ma20 = compute_ma(closes, 20)
    ma60 = compute_ma(closes, 60)
    limit_bar = bars[limit_idx]
    close_bar = bars[close_idx]
    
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
    pullback_closes = [b.close for b in pullback_bars]
    pullback_vols = [b.vol for b in pullback_bars]
    
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
    
    if len(pullback_closes) > 1:
        max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] 
                             for j in range(1, len(pullback_closes)))
    else:
        max_daily_drop = 0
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

test_codes = ['sh_600156', 'sz_000001', 'sh_600010', 'sz_000002', 'sh_600519']
all_signals = []

for tc in test_codes:
    df = Path(f'data/cache/{tc}_day.pkl.gz')
    if not df.exists():
        print(f'{tc} not found')
        continue
    
    bars = load_bars(df)
    code = tc.replace('sh_', '').replace('sz_', '')
    
    recent_amount = [b.amount for b in bars[-20:]]
    avg_amount = sum(recent_amount) / len(recent_amount)
    if avg_amount < 30_000_000:
        print(f'{code} filtered by amount')
        continue
    
    closes = [b.close for b in bars]
    ma13 = compute_ma(closes, 13)
    
    for li in range(20, len(bars) - 5):
        limit_bar = bars[li]
        limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
        
        if limit_date.year != 2026:
            continue
        
        prev_close = bars[li-1].close
        if not is_limit_up(limit_bar, prev_close, code):
            continue
        
        if li + 1 >= len(bars):
            continue
        next_bar = bars[li + 1]
        if is_limit_up(next_bar, limit_bar.close, code):
            continue
        
        best_idx = None
        best_dist = float('inf')
        
        for ci in range(li + 1, min(li + 11, len(bars) - 5)):
            if np.isnan(ma13[ci]):
                continue
            price_vs_ma13 = closes[ci] / ma13[ci]
            if not (0.93 <= price_vs_ma13 <= 1.07):
                continue
            dist = abs(price_vs_ma13 - 1.0)
            if dist < best_dist:
                best_dist = dist
                best_idx = ci
        
        if best_idx is None:
            continue
        
        close_bar = bars[best_idx]
        
        feats = extract_features_for_sample(bars, li, best_idx, code)
        X = np.array([[feats[k] for k in feat_names]])
        score = float(model.predict(X)[0])
        
        buy_idx = None
        buy_type = None
        buy_price = None
        
        if score >= 0.6:
            buy_idx = best_idx
            buy_type = 'A'
            buy_price = close_bar.close
        elif score >= 0.3:
            next_idx = best_idx + 1
            if next_idx < len(bars):
                next_b = bars[next_idx]
                is_yang = next_b.close > next_b.open
                vol_increase = next_b.vol > close_bar.vol * 1.2 if close_bar.vol > 0 else False
                if is_yang and vol_increase:
                    buy_idx = next_idx
                    buy_type = 'B'
                    buy_price = next_b.close
        
        if buy_idx is not None:
            max_ret_3d = max(bars[buy_idx+1:buy_idx+4], key=lambda b: b.high).high / buy_price - 1
            max_ret_5d = max(bars[buy_idx+1:buy_idx+6], key=lambda b: b.high).high / buy_price - 1
            
            ret_3d_close = bars[buy_idx+3].close / buy_price - 1 if buy_idx + 3 < len(bars) else np.nan
            ret_5d_close = bars[buy_idx+5].close / buy_price - 1 if buy_idx + 5 < len(bars) else np.nan
            
            is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
            
            all_signals.append({
                'code': code,
                'limit_date': str(limit_date),
                'buy_type': buy_type,
                'score': score,
                'buy_price': buy_price,
                'max_ret_3d': max_ret_3d,
                'max_ret_5d': max_ret_5d,
                'is_success': is_success,
            })

print(f'Total signals: {len(all_signals)}')
for s in all_signals:
    print(f"  {s['code']} {s['limit_date']} type={s['buy_type']} score={s['score']:.4f} success={s['is_success']}")
