# -*- coding: utf-8 -*-
"""
滚动均线优化器
- 扫描 MA3/5/7/10/13/20 的涨停回踩信号
- 每根均线独立训练LightGBM模型
- 滚动回测最近3个月，自动选择最优（均线+阈值）
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timedelta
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

# 为指定均线窗口提取特征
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
    
    # 关键：用目标均线替代MA13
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

# ============================================================
# 1. 多均线扫描
# ============================================================
MA_WINDOWS = [3, 5, 7, 10, 13, 20]

cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))
all_codes = []
for p in day_files:
    code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
    board = get_board(code)
    if board in ('主板', '创业板', '科创板'):
        all_codes.append((code, p, board))

print(f"扫描股票数: {len(all_codes)}")
print(f"均线窗口: {MA_WINDOWS}")

# daily_signals[ma_window][date] = list of samples
all_samples_by_ma = {w: [] for w in MA_WINDOWS}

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
        
        # 预计算所有均线
        mas = {w: compute_ma(closes, w) for w in MA_WINDOWS}
        
        for li in range(20, len(bars) - 6):
            limit_bar = bars[li]
            limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
            if limit_date.year != 2026: continue
            
            prev_close = bars[li-1].close
            if not is_limit_up(limit_bar, prev_close, code): continue
            if li + 1 >= len(bars): continue
            if is_limit_up(bars[li+1], limit_bar.close, code): continue
            
            # 对每根均线找回踩日
            for w in MA_WINDOWS:
                ma = mas[w]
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
                
                buy_bar = bars[buy_idx]
                
                feats = extract_features(bars, li, best_idx, code, w)
                X_vec = np.array([feats[k] for k in FEAT_NAMES])
                
                # 计算未来收益
                buy_price = buy_bar.open
                future_bars = bars[buy_idx+1:buy_idx+6]
                if len(future_bars) < 5:
                    continue
                max_ret_5d = max(b.high for b in future_bars) / buy_price - 1
                ret_3d_close = bars[buy_idx+3].close / buy_price - 1
                is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
                
                ma13_date = bars[best_idx].dt.date() if hasattr(bars[best_idx].dt, 'date') else bars[best_idx].dt
                
                all_samples_by_ma[w].append({
                    'code': code, 'board': board,
                    'ma_window': w,
                    'ma_date': str(ma13_date),
                    'features': X_vec,
                    'is_success': is_success,
                    'max_ret_5d': max_ret_5d,
                    'ret_3d_close': ret_3d_close,
                    'score': None,  # 后面模型预测填充
                })
    except Exception:
        pass

print("\n" + "="*70)
print("各均线样本统计")
print("="*70)
for w in MA_WINDOWS:
    samples = all_samples_by_ma[w]
    success = sum(1 for s in samples if s['is_success'])
    print(f"  MA{w:2d}: {len(samples):4d} 样本, 基础胜率 {success/max(1,len(samples)):.1%}")

# ============================================================
# 2. 每根均线独立训练模型 + 滚动回测
# ============================================================
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold

print("\n" + "="*70)
print("各均线独立模型训练 + 滚动回测 (最近3个月: 2026-02-01 至 2026-04-24)")
print("="*70)

rolling_start = '2026-02-01'

results_by_ma = {}

for w in MA_WINDOWS:
    samples = all_samples_by_ma[w]
    if len(samples) < 100:
        print(f"\nMA{w}: 样本不足({len(samples)}), 跳过")
        continue
    
    # 分离训练集(1-1月)和测试集(2-4月)
    train_samples = [s for s in samples if s['ma_date'] < rolling_start]
    test_samples = [s for s in samples if s['ma_date'] >= rolling_start]
    
    if len(train_samples) < 50 or len(test_samples) < 30:
        print(f"\nMA{w}: 训练/测试集不足, 跳过")
        continue
    
    X_train = np.array([s['features'] for s in train_samples])
    y_train = np.array([s['is_success'] for s in train_samples])
    X_test = np.array([s['features'] for s in test_samples])
    y_test = np.array([s['is_success'] for s in test_samples])
    
    # 训练模型
    params = {
        'boosting_type': 'gbdt', 'objective': 'binary', 'metric': 'auc',
        'num_leaves': 31, 'max_depth': 5, 'learning_rate': 0.05,
        'feature_fraction': 0.8, 'bagging_fraction': 0.8,
        'bagging_freq': 5, 'verbose': -1
    }
    
    # 5-fold CV获取OOF预测
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X_train))
    
    for fold, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]
        train_data = lgb.Dataset(X_tr, label=y_tr)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        model = lgb.train(params, train_data, num_boost_round=200,
                          valid_sets=[val_data], callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)])
        oof_preds[val_idx] = model.predict(X_val)
    
    # 用全部训练数据重新训练最终模型
    train_data = lgb.Dataset(X_train, label=y_train)
    final_model = lgb.train(params, train_data, num_boost_round=200)
    
    # 在测试集上预测
    test_preds = final_model.predict(X_test)
    for i, s in enumerate(test_samples):
        s['score'] = float(test_preds[i])
    
    # 分析特征重要性
    importance = final_model.feature_importance(importance_type='gain')
    top_feat_idx = np.argsort(importance)[::-1][:5]
    top_feats = [(FEAT_NAMES[i], importance[i]) for i in top_feat_idx]
    
    # 滚动回测不同阈值
    print(f"\nMA{w}: 训练{len(train_samples)} | 测试{len(test_samples)} | 基础胜率{np.mean(y_test):.1%}")
    print(f"  Top5特征: {', '.join(f'{n}({v:.0f})' for n, v in top_feats)}")
    
    ma_results = []
    for thresh in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        selected = [s for s in test_samples if s['score'] >= thresh]
        if len(selected) < 5:
            continue
        success = [s for s in selected if s['is_success']]
        fail = [s for s in selected if not s['is_success']]
        wr = len(success) / len(selected)
        avg_succ = np.mean([s['max_ret_5d'] for s in success]) if success else 0
        avg_fail = np.mean([s['max_ret_5d'] for s in fail]) if fail else 0
        exp = wr * avg_succ - (1 - wr) * abs(avg_fail)
        
        # TOP 2 子集
        selected_sorted = sorted(selected, key=lambda x: x['score'], reverse=True)
        top2 = selected_sorted[:2]
        top2_success = [s for s in top2 if s['is_success']]
        top2_wr = len(top2_success) / len(top2) if top2 else 0
        top2_exp = sum(s['max_ret_5d'] for s in top2_success) / len(top2) - sum(s['max_ret_5d'] for s in top2 if not s['is_success']) / len(top2) if top2 else 0
        
        ma_results.append({
            'thresh': thresh, 'n': len(selected),
            'wr': wr, 'exp': exp,
            'top2_wr': top2_wr, 'top2_exp': top2_exp,
        })
    
    results_by_ma[w] = ma_results
    
    # 打印该均线最优阈值
    if ma_results:
        best = max(ma_results, key=lambda x: x['exp'])
        best_top2 = max(ma_results, key=lambda x: x['top2_exp'])
        print(f"  最优(全部): score>={best['thresh']}, {best['n']}sig, WR={best['wr']:.1%}, EXP={best['exp']:.1%}")
        print(f"  最优(TOP2): score>={best_top2['thresh']}, WR={best_top2['top2_wr']:.1%}, EXP={best_top2['top2_exp']:.1%}")

# ============================================================
# 3. 全面对比表
# ============================================================
print("\n" + "="*90)
print("各均线 × 阈值 滚动回测对比表 (最近3个月测试集)")
print("="*90)
print(f"{'均线':<6} {'阈值':>6} {'信号数':>7} {'胜率':>8} {'期望':>8} {'TOP2胜率':>10} {'TOP2期望':>10}")
print("-"*90)

all_rows = []
for w in MA_WINDOWS:
    if w not in results_by_ma:
        continue
    for r in results_by_ma[w]:
        all_rows.append({**r, 'ma': w})
        print(f"MA{w:<4} {r['thresh']:>6.2f} {r['n']:>7} {r['wr']:>7.1%} {r['exp']:>7.1%} {r['top2_wr']:>9.1%} {r['top2_exp']:>9.1%}")

# 排序找出最优
print("\n" + "="*90)
print("按 TOP2 期望收益排序 (TOP 10)")
print("="*90)
all_rows.sort(key=lambda x: x['top2_exp'], reverse=True)
for i, r in enumerate(all_rows[:10], 1):
    print(f"{i}. MA{r['ma']} + score>={r['thresh']:.2f}: TOP2胜率{r['top2_wr']:.1%}, TOP2期望{r['top2_exp']:.1%}, 总信号{r['n']}")

print("\n" + "="*90)
print("按 全部信号 期望收益排序 (TOP 10)")
print("="*90)
all_rows.sort(key=lambda x: x['exp'], reverse=True)
for i, r in enumerate(all_rows[:10], 1):
    print(f"{i}. MA{r['ma']} + score>={r['thresh']:.2f}: 胜率{r['wr']:.1%}, 期望{r['exp']:.1%}, 信号{r['n']}")

# ============================================================
# 4. 推荐最优组合
# ============================================================
print("\n" + "="*90)
print("【推荐最优组合】")
print("="*90)

best_overall = max(all_rows, key=lambda x: x['top2_exp'])
print(f"\n最优方案: MA{best_overall['ma']} + score ≥ {best_overall['thresh']:.2f}, 取TOP 2")
print(f"  测试集表现: TOP2胜率 {best_overall['top2_wr']:.1%}, TOP2期望 {best_overall['top2_exp']:.1%}")
print(f"  总信号数: {best_overall['n']}")

# 保存最优配置
best_config = {
    'ma_window': int(best_overall['ma']),
    'score_threshold': float(best_overall['thresh']),
    'top_n': 2,
    'expected_wr': float(best_overall['top2_wr']),
    'expected_return': float(best_overall['top2_exp']),
    'rolling_period': '2026-02-01 to 2026-04-24',
    'train_period': '2026-01-01 to 2026-01-31',
}

config_file = 'data/training/rolling_ma_best_config.json'
with open(config_file, 'w', encoding='utf-8') as f:
    json.dump(best_config, f, ensure_ascii=False, indent=2)
print(f"\n最优配置已保存: {config_file}")
