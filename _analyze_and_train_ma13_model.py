# -*- coding: utf-8 -*-
"""
分析涨停回调MA13模式共性 + 训练LightGBM分类模型
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from datetime import date
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def is_main_board_from_stem(stem):
    code = stem.replace('_day', '').replace('sh_', '').replace('sz_', '')
    return code.startswith(('600', '601', '603', '605', '000', '001', '002', '003'))


def compute_ma(closes, window):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma


def extract_features_for_sample(bars, limit_idx, close_idx):
    """为单个样本提取详细特征"""
    closes = [b.close for b in bars]
    highs = [b.high for b in bars]
    lows = [b.low for b in bars]
    opens = [b.open for b in bars]
    vols = [b.vol for b in bars]
    amounts = [b.amount for b in bars]
    
    ma5 = compute_ma(closes, 5)
    ma10 = compute_ma(closes, 10)
    ma13 = compute_ma(closes, 13)
    ma20 = compute_ma(closes, 20)
    ma60 = compute_ma(closes, 60)
    
    limit_bar = bars[limit_idx]
    close_bar = bars[close_idx]
    
    feats = {}
    
    # 涨停日特征
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx-1].close) / bars[limit_idx-1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma13'] = limit_bar.close / ma13[limit_idx] if not np.isnan(ma13[limit_idx]) else 1.0
    feats['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
    feats['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0
    
    # 涨停前5天平均成交量
    avg_vol_pre5 = np.mean(vols[limit_idx-5:limit_idx]) if limit_idx >= 5 else vols[limit_idx]
    feats['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    
    # 回调特征
    pullback_bars = bars[limit_idx+1:close_idx+1]
    pullback_closes = [b.close for b in pullback_bars]
    pullback_vols = [b.vol for b in pullback_bars]
    
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
    
    # 回调期间最大单日跌幅
    max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] 
                         for j in range(1, len(pullback_closes))) if len(pullback_closes) > 1 else 0
    feats['max_daily_drop'] = max_daily_drop
    
    # 回调期间阴线数量
    yin_count = sum(1 for b in pullback_bars if b.close < b.open)
    feats['yin_ratio'] = yin_count / len(pullback_bars) if pullback_bars else 0
    
    # 回调期间平均成交量 / 涨停日成交量
    avg_pullback_vol = np.mean(pullback_vols) if pullback_vols else limit_bar.vol
    feats['pullback_vol_ratio'] = avg_pullback_vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
    
    # MA13日特征
    feats['close_vs_ma5'] = close_bar.close / ma5[close_idx] if not np.isnan(ma5[close_idx]) else 1.0
    feats['close_vs_ma10'] = close_bar.close / ma10[close_idx] if not np.isnan(ma10[close_idx]) else 1.0
    feats['close_vs_ma13'] = close_bar.close / ma13[close_idx] if not np.isnan(ma13[close_idx]) else 1.0
    feats['close_vs_ma20'] = close_bar.close / ma20[close_idx] if not np.isnan(ma20[close_idx]) else 1.0
    feats['close_vs_ma60'] = close_bar.close / ma60[close_idx] if not np.isnan(ma60[close_idx]) else 1.0
    
    # MA13日K线形态
    feats['close_bar_body'] = (close_bar.close - close_bar.open) / close_bar.close
    feats['close_bar_amp'] = (close_bar.high - close_bar.low) / close_bar.close
    feats['close_bar_shadow_lower'] = (min(close_bar.close, close_bar.open) - close_bar.low) / close_bar.close
    feats['close_bar_shadow_upper'] = (close_bar.high - max(close_bar.close, close_bar.open)) / close_bar.close
    
    # 成交量特征
    feats['close_vol_ratio'] = close_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    feats['close_vol_vs_limit'] = close_bar.vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
    
    # 涨停日到MA13日的价格变化
    feats['limit_to_close_ret'] = (close_bar.close - limit_bar.close) / limit_bar.close
    
    # 多均线位置（趋势判断）
    feats['ma5_vs_ma10'] = ma5[close_idx] / ma10[close_idx] if not np.isnan(ma5[close_idx]) and not np.isnan(ma10[close_idx]) else 1.0
    feats['ma10_vs_ma20'] = ma10[close_idx] / ma20[close_idx] if not np.isnan(ma10[close_idx]) and not np.isnan(ma20[close_idx]) else 1.0
    feats['ma20_vs_ma60'] = ma20[close_idx] / ma60[close_idx] if not np.isnan(ma20[close_idx]) and not np.isnan(ma60[close_idx]) else 1.0
    
    return feats


def main():
    print("=== 涨停回调MA13模式：共性分析 + 模型训练 ===\n")
    
    # 加载样本
    with open('limit_up_near_ma13_samples.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    samples = data['samples']
    print(f"总样本: {len(samples)}")
    
    success = [s for s in samples if s['is_success']]
    fail = [s for s in samples if not s['is_success']]
    print(f"成功: {len(success)}, 失败: {len(fail)}\n")
    
    # 加载所有股票的日线数据索引
    cache_dir = Path('data/cache')
    day_files = {p.stem.replace('_day', '').replace('sh_', '').replace('sz_', ''): p 
                 for p in cache_dir.glob('*_day.pkl.gz') if is_main_board_from_stem(p.stem)}
    
    # 提取特征
    from datetime import datetime
    
    X_list = []
    y_list = []
    feat_names = None
    sample_meta = []
    
    for idx, s in enumerate(samples):
        if idx % 50 == 0 and idx > 0:
            print(f"  已提取 {idx}/{len(samples)} 个样本特征...")
        
        code = s['code']
        if code not in day_files:
            continue
        
        try:
            bars = load_bars(day_files[code])
            limit_date = datetime.strptime(s['limit_date'], '%Y-%m-%d').date()
            close_date = datetime.strptime(s['close_date'], '%Y-%m-%d').date()
            
            # 找索引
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
            
            feats = extract_features_for_sample(bars, limit_idx, close_idx)
            if feat_names is None:
                feat_names = list(feats.keys())
            
            X_list.append([feats[k] for k in feat_names])
            y_list.append(1 if s['is_success'] else 0)
            sample_meta.append(s)
        except Exception as e:
            pass
    
    print(f"\n有效特征样本: {len(X_list)}")
    
    if len(X_list) < 50:
        print("样本太少，无法训练模型")
        return
    
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
    
    X = np.array(X_list)
    y = np.array(y_list)
    
    # 划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"训练集: {len(X_train)} (正例{sum(y_train)}, 负例{len(y_train)-sum(y_train)})")
    print(f"测试集: {len(X_test)} (正例{sum(y_test)}, 负例{len(y_test)-sum(y_test)})\n")
    
    # 训练模型
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
    
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 5,
        'min_data_in_leaf': 10,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42,
    }
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[train_data, test_data],
        callbacks=[lgb.early_stopping(stopping_rounds=30), lgb.log_evaluation(period=0)]
    )
    
    # 评估
    y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    auc = roc_auc_score(y_test, y_pred_proba)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    
    print("=" * 60)
    print("模型评估（测试集）")
    print("=" * 60)
    print(f"AUC:      {auc:.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:   {rec:.4f}")
    
    # 特征重要性
    importance = model.feature_importance(importance_type='gain')
    feat_imp = sorted(zip(feat_names, importance), key=lambda x: x[1], reverse=True)
    
    print("\n" + "=" * 60)
    print("特征重要性 (Gain)")
    print("=" * 60)
    for name, imp in feat_imp[:15]:
        print(f"  {name:<25} {imp:>10.1f}")
    
    # 保存模型
    model_data = {
        'model': model,
        'feature_names': feat_names,
        'params': params,
        'auc': auc,
        'accuracy': acc,
    }
    with open('data/training/limit_up_ma13_ranker.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    print(f"\n模型已保存到: data/training/limit_up_ma13_ranker.pkl")
    
    # === 共性分析 ===
    print("\n" + "=" * 60)
    print("成功 vs 失败 样本共性分析")
    print("=" * 60)
    
    # 用训练好的模型给所有样本打分
    all_proba = model.predict(X, num_iteration=model.best_iteration)
    for i, s in enumerate(sample_meta):
        s['model_score'] = round(float(all_proba[i]), 4)
    
    # 按分数分桶看胜率
    print("\n按模型预测概率分层的胜率:")
    for threshold in [0.8, 0.7, 0.6, 0.5, 0.4, 0.3]:
        subset = [s for s in sample_meta if s['model_score'] >= threshold]
        if len(subset) >= 5:
            pos = sum(1 for s in subset if s['is_success'])
            avg_ret = np.mean([s['ret_3d_close'] for s in subset if s['ret_3d_close'] is not None])
            print(f"  score>={threshold}: {pos}/{len(subset)} = {pos/len(subset):.1%}, 平均3天收盘收益={avg_ret:.2%}")
    
    # 关键特征的分层分析
    print("\n关键特征分层:")
    
    # 1. price_vs_ma13
    for low, high in [(0.93, 0.97), (0.97, 1.0), (1.0, 1.03), (1.03, 1.07)]:
        subset = [s for s in samples if low <= s['price_vs_ma13'] < high]
        if len(subset) >= 5:
            pos = sum(1 for s in subset if s['is_success'])
            print(f"  MA13位置 [{low:.2f}, {high:.2f}): {pos}/{len(subset)} = {pos/len(subset):.1%}")
    
    # 2. pullback_depth
    depths_success = [s['pullback_depth'] for s in success]
    depths_fail = [s['pullback_depth'] for s in fail]
    print(f"\n  回调深度 - 成功样本: 中位数={np.median(depths_success):.2%}, 均值={np.mean(depths_success):.2%}")
    print(f"  回调深度 - 失败样本: 中位数={np.median(depths_fail):.2%}, 均值={np.mean(depths_fail):.2%}")
    
    # 3. pullback_days
    days_success = [s['pullback_days'] for s in success]
    days_fail = [s['pullback_days'] for s in fail]
    print(f"\n  回调天数 - 成功样本: 中位数={np.median(days_success):.0f}, 均值={np.mean(days_success):.1f}")
    print(f"  回调天数 - 失败样本: 中位数={np.median(days_fail):.0f}, 均值={np.mean(days_fail):.1f}")
    
    # 保存带分数的样本
    with open('limit_up_near_ma13_samples_scored.json', 'w', encoding='utf-8') as f:
        json.dump({'samples': sample_meta, 'feat_names': feat_names, 'feat_importance': [(n, int(i)) for n, i in feat_imp[:20]]}, 
                  f, ensure_ascii=False, indent=2)
    print(f"\n带分数的样本已保存到: limit_up_near_ma13_samples_scored.json")


if __name__ == '__main__':
    main()
