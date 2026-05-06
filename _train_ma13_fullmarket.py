# -*- coding: utf-8 -*-
"""
全市场涨停回调MA13模式：分析 + 训练模型（含300/688，排除主板ST）
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from datetime import datetime
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def compute_ma(closes, window):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma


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
    
    # 板块特征
    feats['is_cyb'] = 1.0 if code.startswith(('300', '301')) else 0.0
    feats['is_kcb'] = 1.0 if code.startswith(('688', '689')) else 0.0
    
    return feats


def main():
    print("=== 全市场涨停回调MA13模式：分析 + 模型训练 ===\n")
    
    with open('limit_up_ma13_fullmarket_samples.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    samples = data['samples']
    print(f"总样本: {len(samples)}, 成功: {sum(s['is_success'] for s in samples)}, 失败: {sum(not s['is_success'] for s in samples)}\n")
    
    cache_dir = Path('data/cache')
    
    # 提取所有特征
    X_list = []
    y_list = []
    feat_names = None
    sample_meta = []
    
    for idx, s in enumerate(samples):
        code = s['code'].replace('.pkl', '')
        market = s['market']
        df = cache_dir / f"{market}_{code}_day.pkl.gz"
        
        if not df.exists():
            continue
        
        try:
            bars = load_bars(df)
            limit_date = datetime.strptime(s['limit_date'], '%Y-%m-%d').date()
            close_date = datetime.strptime(s['close_date'], '%Y-%m-%d').date()
            
            limit_idx = None
            close_idx = None
            for i, b in enumerate(bars):
                bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if bd == limit_date:
                    limit_idx = i
                if bd == close_date:
                    close_idx = i
            
            if limit_idx is None or close_idx is None:
                continue
            
            feats = extract_features_for_sample(bars, limit_idx, close_idx, code.replace('.pkl', ''))
            if feat_names is None:
                feat_names = list(feats.keys())
            
            X_list.append([feats[k] for k in feat_names])
            y_list.append(1 if s['is_success'] else 0)
            sample_meta.append({**s, **feats})
        except Exception:
            pass
    
    X = np.array(X_list)
    y = np.array(y_list)
    print(f"有效特征样本: {len(X)}\n")
    
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
    
    # 5折交叉验证
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    aucs = []
    accs = []
    precs = []
    recs = []
    f1s = []
    
    all_oof_preds = np.zeros(len(y))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'learning_rate': 0.05,
            'num_leaves': 15,
            'max_depth': 4,
            'min_data_in_leaf': 15,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42,
            'is_unbalance': True,
        }
        
        model = lgb.train(
            params,
            train_data,
            num_boost_round=300,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=0)]
        )
        
        val_pred = model.predict(X_val, num_iteration=model.best_iteration)
        all_oof_preds[val_idx] = val_pred
        
        auc = roc_auc_score(y_val, val_pred)
        best_f1 = 0
        best_thresh = 0.5
        for t in np.arange(0.2, 0.8, 0.05):
            p = (val_pred >= t).astype(int)
            f = f1_score(y_val, p, zero_division=0)
            if f > best_f1:
                best_f1 = f
                best_thresh = t
        
        val_pred_bin = (val_pred >= best_thresh).astype(int)
        acc = accuracy_score(y_val, val_pred_bin)
        prec = precision_score(y_val, val_pred_bin, zero_division=0)
        rec = recall_score(y_val, val_pred_bin, zero_division=0)
        f1 = f1_score(y_val, val_pred_bin, zero_division=0)
        
        aucs.append(auc)
        accs.append(acc)
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        
        print(f"Fold {fold+1}: AUC={auc:.4f}, F1={f1:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, thresh={best_thresh:.2f}")
    
    print(f"\n{'='*60}")
    print("5折交叉验证结果")
    print(f"{'='*60}")
    print(f"AUC:     {np.mean(aucs):.4f} (+/- {np.std(aucs):.4f})")
    print(f"F1:      {np.mean(f1s):.4f} (+/- {np.std(f1s):.4f})")
    print(f"Precision: {np.mean(precs):.4f} (+/- {np.std(precs):.4f})")
    print(f"Recall:  {np.mean(recs):.4f} (+/- {np.std(recs):.4f})")
    print(f"Accuracy: {np.mean(accs):.4f} (+/- {np.std(accs):.4f})")
    
    # 全量训练最终模型
    print(f"\n全量训练最终模型...")
    train_data = lgb.Dataset(X, label=y)
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.03,
        'num_leaves': 15,
        'max_depth': 4,
        'min_data_in_leaf': 15,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42,
        'is_unbalance': True,
    }
    
    final_model = lgb.train(params, train_data, num_boost_round=150)
    
    # OOF预测分层分析
    for i, s in enumerate(sample_meta):
        s['oof_score'] = round(float(all_oof_preds[i]), 4)
    
    print(f"\n{'='*60}")
    print("OOF预测分层胜率")
    print(f"{'='*60}")
    
    for thresh in [0.7, 0.6, 0.5, 0.4, 0.3]:
        subset = [s for s in sample_meta if s['oof_score'] >= thresh]
        if len(subset) >= 10:
            pos = sum(1 for s in subset if s['is_success'])
            avg_ret = np.mean([s['ret_3d_close'] for s in subset if s['ret_3d_close'] is not None])
            print(f"  score>={thresh}: {pos}/{len(subset)} = {pos/len(subset):.1%}, 平均3天收盘收益={avg_ret:.2%}")
    
    # 特征重要性
    importance = final_model.feature_importance(importance_type='gain')
    feat_imp = sorted(zip(feat_names, importance), key=lambda x: x[1], reverse=True)
    
    print(f"\n{'='*60}")
    print("特征重要性 (Gain)")
    print(f"{'='*60}")
    for name, imp in feat_imp[:15]:
        print(f"  {name:<25} {imp:>10.1f}")
    
    # 保存模型
    model_data = {
        'model': final_model,
        'feature_names': feat_names,
        'cv_auc': float(np.mean(aucs)),
        'cv_f1': float(np.mean(f1s)),
    }
    with open('data/training/limit_up_ma13_fullmarket_ranker.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    print(f"\n模型已保存到: data/training/limit_up_ma13_fullmarket_ranker.pkl")
    
    # 共性分析
    print(f"\n{'='*60}")
    print("成功 vs 失败 关键差异")
    print(f"{'='*60}")
    
    success_meta = [s for s in sample_meta if s['is_success']]
    fail_meta = [s for s in sample_meta if not s['is_success']]
    
    for feat in ['close_vs_ma13', 'close_vs_ma20', 'pullback_depth', 'pullback_days', 
                 'close_bar_amp', 'close_vol_vs_limit', 'limit_vs_ma20', 'yin_ratio',
                 'is_cyb', 'is_kcb']:
        s_vals = [s[feat] for s in success_meta]
        f_vals = [s[feat] for s in fail_meta]
        print(f"\n  {feat}:")
        print(f"    成功: 中位数={np.median(s_vals):.4f}, 均值={np.mean(s_vals):.4f}")
        print(f"    失败: 中位数={np.median(f_vals):.4f}, 均值={np.mean(f_vals):.4f}")
    
    # MA13位置分层
    print(f"\n  MA13位置分层胜率:")
    for low, high in [(0.93, 0.97), (0.97, 1.0), (1.0, 1.03), (1.03, 1.07)]:
        subset = [s for s in sample_meta if low <= s['close_vs_ma13'] < high]
        if len(subset) >= 10:
            pos = sum(1 for s in subset if s['is_success'])
            print(f"    [{low:.2f}, {high:.2f}): {pos}/{len(subset)} = {pos/len(subset):.1%}")
    
    # 板块差异
    print(f"\n  按板块分层:")
    for board in ['主板', '创业板', '科创板']:
        subset = [s for s in sample_meta if s['board'] == board]
        if len(subset) >= 10:
            pos = sum(1 for s in subset if s['is_success'])
            print(f"    {board}: {pos}/{len(subset)} = {pos/len(subset):.1%}")
    
    with open('limit_up_ma13_fullmarket_scored.json', 'w', encoding='utf-8') as f:
        json.dump({
            'samples': sample_meta,
            'feat_names': feat_names,
            'feat_importance': [(n, int(i)) for n, i in feat_imp[:20]],
            'cv_results': {
                'auc_mean': float(np.mean(aucs)),
                'auc_std': float(np.std(aucs)),
                'f1_mean': float(np.mean(f1s)),
                'f1_std': float(np.std(f1s)),
            }
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: limit_up_ma13_fullmarket_scored.json")


if __name__ == '__main__':
    main()
