# -*- coding: utf-8 -*-
"""
Step 1: 训练并保存 MA10 专用模型
用全部2026年数据训练，保存为 rolling_ma10_model.pkl
"""
import sys, gzip, pickle, warnings
from pathlib import Path
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold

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

MA_WINDOW = 10

cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))
all_codes = []
for p in day_files:
    code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
    board = get_board(code)
    if board in ('主板', '创业板', '科创板'):
        all_codes.append((code, p, board))

print(f"扫描股票数: {len(all_codes)}")
print(f"训练均线: MA{MA_WINDOW}")

samples = []

for idx, (code, df, board) in enumerate(all_codes):
    if idx % 1000 == 0 and idx > 0:
        print(f"  已扫描 {idx} 只，找到 {len(samples)} 个样本...")
    try:
        bars = load_bars(df)
        if len(bars) < 80: continue
        recent_amount = [b.amount for b in bars[-20:]]
        avg_amount = sum(recent_amount) / len(recent_amount)
        if avg_amount < 30_000_000: continue
        
        closes = [b.close for b in bars]
        ma = compute_ma(closes, MA_WINDOW)
        
        for li in range(20, len(bars) - 6):
            limit_bar = bars[li]
            limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
            if limit_date.year != 2026: continue
            
            prev_close = bars[li-1].close
            if not is_limit_up(limit_bar, prev_close, code): continue
            if li + 1 >= len(bars): continue
            if is_limit_up(bars[li+1], limit_bar.close, code): continue
            
            best_idx = None; best_dist = float('inf')
            for ci in range(li + 1, min(li + 11, len(bars) - 5)):
                if np.isnan(ma[ci]): continue
                price_vs_ma = closes[ci] / ma[ci]
                if not (0.93 <= price_vs_ma <= 1.07): continue
                dist = abs(price_vs_ma - 1.0)
                if dist < best_dist:
                    best_dist = dist; best_idx = ci
            
            if best_idx is None: continue
            
            buy_idx = best_idx + 1
            if buy_idx >= len(bars): continue
            
            buy_price = bars[buy_idx].open
            future_bars = bars[buy_idx+1:buy_idx+6]
            if len(future_bars) < 5: continue
            max_ret_5d = max(b.high for b in future_bars) / buy_price - 1
            ret_3d_close = bars[buy_idx+3].close / buy_price - 1
            is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
            
            feats = extract_features(bars, li, best_idx, code, MA_WINDOW)
            X_vec = np.array([feats[k] for k in FEAT_NAMES])
            
            samples.append({
                'features': X_vec,
                'is_success': is_success,
                'max_ret_5d': max_ret_5d,
            })
    except Exception:
        pass

print(f"\n总样本数: {len(samples)}")
success_count = sum(1 for s in samples if s['is_success'])
print(f"正样本: {success_count} ({success_count/len(samples):.1%})")

# 训练模型
X = np.array([s['features'] for s in samples])
y = np.array([s['is_success'] for s in samples])

params = {
    'boosting_type': 'gbdt', 'objective': 'binary', 'metric': 'auc',
    'num_leaves': 31, 'max_depth': 5, 'learning_rate': 0.05,
    'feature_fraction': 0.8, 'bagging_fraction': 0.8,
    'bagging_freq': 5, 'verbose': -1
}

# 5-fold CV
print("\n5-Fold CV训练...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X))
auc_scores = []

for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
    X_tr, X_val = X[tr_idx], X[val_idx]
    y_tr, y_val = y[tr_idx], y[val_idx]
    train_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    model = lgb.train(params, train_data, num_boost_round=200,
                      valid_sets=[val_data], callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])
    oof_preds[val_idx] = model.predict(X_val)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_val, oof_preds[val_idx])
    auc_scores.append(auc)
    print(f"  Fold {fold+1}: AUC = {auc:.4f}")

print(f"\n平均CV AUC: {np.mean(auc_scores):.4f}")

# 用全部数据训练最终模型
print("训练最终模型...")
train_data = lgb.Dataset(X, label=y)
final_model = lgb.train(params, train_data, num_boost_round=200)

# 特征重要性
importance = final_model.feature_importance(importance_type='gain')
top_idx = np.argsort(importance)[::-1][:10]
print("\nTop 10 特征重要性:")
for i in top_idx:
    print(f"  {FEAT_NAMES[i]}: {importance[i]:.1f}")

# 保存模型
model_data = {
    'model': final_model,
    'feature_names': FEAT_NAMES,
    'ma_window': MA_WINDOW,
    'cv_auc': float(np.mean(auc_scores)),
    'sample_count': len(samples),
}

output_path = Path('data/training/rolling_ma10_model.pkl')
output_path.parent.mkdir(parents=True, exist_ok=True)
with open(output_path, 'wb') as f:
    pickle.dump(model_data, f)

print(f"\n模型已保存: {output_path}")
print(f"  MA窗口: {MA_WINDOW}")
print(f"  CV AUC: {np.mean(auc_scores):.4f}")
print(f"  样本数: {len(samples)}")
