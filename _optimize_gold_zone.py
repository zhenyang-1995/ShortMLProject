# -*- coding: utf-8 -*-
"""
黄金区间（回调4-6%，洗盘收回）信号优化：
1. 叠加专用LightGBM模型
2. 加入大盘20日均线过滤
3. 加入板块/地区集中度过滤
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')

# 加载真实行业映射（来自tushare）
SECTOR_MAPPING = {}
sector_path = Path('data/cache/code_to_sector_tushare.json')
if sector_path.exists():
    with open(sector_path, 'r', encoding='utf-8') as f:
        SECTOR_MAPPING = json.load(f)
    print(f"已加载真实行业映射: {len(SECTOR_MAPPING)} 只")
else:
    print("警告: 未找到真实行业映射文件，将使用代码前3位作为fallback")

# 加载ST股列表
ST_CODES = set()
st_path = Path('data/cache/st_codes_tushare.json')
if st_path.exists():
    with open(st_path, 'r', encoding='utf-8') as f:
        ST_CODES = set(json.load(f))
    print(f"已加载ST股列表: {len(ST_CODES)} 只")
from data.tdx_parser import Bar
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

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

def ma_vec(arr, w):
    c = np.cumsum(arr, dtype=float)
    c[w:] = c[w:] - c[:-w]
    out = np.full_like(arr, np.nan)
    out[w-1:] = c[w-1:] / w
    return out

def compute_ma(closes, window):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma

# ------------------------------------------------------------------
# 黄金区间参数
# ------------------------------------------------------------------
MA_WINDOWS = [3, 5, 7, 10, 13]
BREAK_LOW_PCT = 0.02
RECLAIM_PCT = 0.99
DEPTH_MIN = -0.06
DEPTH_MAX = -0.04
MA_RANGE = (0.93, 1.07)

# ------------------------------------------------------------------
# 特征提取
# ------------------------------------------------------------------
def extract_features(bars, limit_idx, ci, code, mas):
    ma5, ma10, ma13, ma20, ma60 = mas
    limit_bar = bars[limit_idx]
    close_bar = bars[ci]
    closes = np.array([b.close for b in bars])
    vols = np.array([b.vol for b in bars], dtype=float)

    pullback_bars = bars[limit_idx + 1:ci + 1]
    pullback_closes = np.array([b.close for b in pullback_bars])
    pullback_vols = np.array([b.vol for b in pullback_bars], dtype=float)

    feats = {}
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx - 1].close) / bars[limit_idx - 1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma13'] = limit_bar.close / ma13[limit_idx] if not np.isnan(ma13[limit_idx]) else 1.0
    feats['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
    feats['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0

    avg_vol_pre5 = np.mean(vols[max(0, limit_idx - 5):limit_idx]) if limit_idx > 0 else vols[limit_idx]
    feats['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0

    feats['pullback_days'] = ci - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close if pullback_bars else 0.0

    if len(pullback_closes) > 1:
        max_daily_drop = np.min((pullback_closes[1:] - pullback_closes[:-1]) / pullback_closes[:-1])
    else:
        max_daily_drop = 0.0
    feats['max_daily_drop'] = max_daily_drop

    yin_count = sum(1 for b in pullback_bars if b.close < b.open)
    feats['yin_ratio'] = yin_count / len(pullback_bars) if pullback_bars else 0

    avg_pullback_vol = np.mean(pullback_vols) if len(pullback_vols) > 0 else limit_bar.vol
    feats['pullback_vol_ratio'] = avg_pullback_vol / limit_bar.vol if limit_bar.vol > 0 else 1.0

    feats['close_vs_ma5'] = close_bar.close / ma5[ci] if not np.isnan(ma5[ci]) else 1.0
    feats['close_vs_ma10'] = close_bar.close / ma10[ci] if not np.isnan(ma10[ci]) else 1.0
    feats['close_vs_ma13'] = close_bar.close / ma13[ci] if not np.isnan(ma13[ci]) else 1.0
    feats['close_vs_ma20'] = close_bar.close / ma20[ci] if not np.isnan(ma20[ci]) else 1.0
    feats['close_vs_ma60'] = close_bar.close / ma60[ci] if not np.isnan(ma60[ci]) else 1.0

    feats['close_bar_body'] = (close_bar.close - close_bar.open) / close_bar.close
    feats['close_bar_amp'] = (close_bar.high - close_bar.low) / close_bar.close
    feats['close_bar_shadow_lower'] = (min(close_bar.close, close_bar.open) - close_bar.low) / close_bar.close
    feats['close_bar_shadow_upper'] = (close_bar.high - max(close_bar.close, close_bar.open)) / close_bar.close

    feats['close_vol_ratio'] = close_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    feats['close_vol_vs_limit'] = close_bar.vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
    feats['limit_to_close_ret'] = (close_bar.close - limit_bar.close) / limit_bar.close

    feats['ma5_vs_ma10'] = ma5[ci] / ma10[ci] if not np.isnan(ma5[ci]) and not np.isnan(ma10[ci]) else 1.0
    feats['ma10_vs_ma20'] = ma10[ci] / ma20[ci] if not np.isnan(ma10[ci]) and not np.isnan(ma20[ci]) else 1.0
    feats['ma20_vs_ma60'] = ma20[ci] / ma60[ci] if not np.isnan(ma20[ci]) and not np.isnan(ma60[ci]) else 1.0

    feats['is_cyb'] = 1.0 if code.startswith(('300', '301')) else 0.0
    feats['is_kcb'] = 1.0 if code.startswith(('688', '689')) else 0.0

    # 黄金区间特有特征
    limit_low = limit_bar.low
    pullback_low = min(b.low for b in pullback_bars)
    feats['broke_limit_low'] = 1.0 if pullback_low < limit_low * (1 - BREAK_LOW_PCT) else 0.0
    feats['reclaim_strength'] = close_bar.close / limit_low if limit_low > 0 else 1.0
    feats['depth'] = feats['pullback_depth']
    feats['price_vs_limit_low'] = pullback_low / limit_low if limit_low > 0 else 1.0

    return feats

FEAT_NAMES = [
    'limit_ret', 'limit_vs_ma5', 'limit_vs_ma10', 'limit_vs_ma13', 'limit_vs_ma20', 'limit_vs_ma60',
    'limit_vol_ratio', 'pullback_days', 'pullback_depth', 'max_daily_drop', 'yin_ratio',
    'pullback_vol_ratio', 'close_vs_ma5', 'close_vs_ma10', 'close_vs_ma13', 'close_vs_ma20', 'close_vs_ma60',
    'close_bar_body', 'close_bar_amp', 'close_bar_shadow_lower', 'close_bar_shadow_upper',
    'close_vol_ratio', 'close_vol_vs_limit', 'limit_to_close_ret',
    'ma5_vs_ma10', 'ma10_vs_ma20', 'ma20_vs_ma60', 'is_cyb', 'is_kcb',
    'broke_limit_low', 'reclaim_strength', 'depth', 'price_vs_limit_low'
]

# ------------------------------------------------------------------
# 扫描黄金区间信号
# ------------------------------------------------------------------
def scan_gold_signals(years):
    cache_dir = Path('data/cache')
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    results = []
    print(f"扫描 {years} 年黄金区间信号...")

    for idx, p in enumerate(day_files):
        if idx % 1000 == 0 and idx > 0:
            print(f"  已扫 {idx} 只，候选 {len(results)} ...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        # 过滤ST股
        if code in ST_CODES:
            continue
        board = get_board(code)
        if board not in ('主板', '创业板', '科创板'):
            continue

        try:
            bars = load_bars(p)
        except Exception:
            continue
        if len(bars) < 80:
            continue

        dates = np.array([b.dt.year if hasattr(b.dt, 'year') else int(str(b.dt)[:4]) for b in bars])
        if not any(np.any(dates == y) for y in years):
            continue

        recent_amount = np.array([b.amount for b in bars[-20:]])
        if np.mean(recent_amount) < 30_000_000:
            continue

        closes = np.array([b.close for b in bars], dtype=float)
        n = len(bars)
        mas_all = {
            3: ma_vec(closes, 3), 5: ma_vec(closes, 5), 7: ma_vec(closes, 7),
            10: ma_vec(closes, 10), 13: ma_vec(closes, 13), 20: ma_vec(closes, 20), 60: ma_vec(closes, 60),
        }
        mas = (mas_all[5], mas_all[10], mas_all[13], mas_all[20], mas_all[60])

        prev_closes = np.roll(closes, 1)
        prev_closes[0] = closes[0]

        for li in range(1, n - 8):
            if dates[li] not in years:
                continue
            ret = (closes[li] - prev_closes[li]) / prev_closes[li]
            is_limit = False
            if code.startswith(('300', '301', '688', '689')):
                if ret >= 0.19 and not (0.09 <= ret < 0.13):
                    is_limit = True
            else:
                if ret >= 0.095:
                    is_limit = True
            if not is_limit:
                continue
            if li + 1 < n:
                ret2 = (closes[li + 1] - closes[li]) / closes[li]
                if (code.startswith(('300', '301', '688', '689')) and ret2 >= 0.19) or \
                   (not code.startswith(('300', '301', '688', '689')) and ret2 >= 0.095):
                    continue

            limit_bar = bars[li]
            limit_low = limit_bar.low
            limit_close = limit_bar.close

            for ci in range(li + 1, min(li + 12, n - 5)):
                pullback_bars = bars[li + 1:ci + 1]
                if len(pullback_bars) < 2:
                    continue

                pullback_low = min(b.low for b in pullback_bars)
                pullback_close_low = min(b.close for b in pullback_bars)

                # 黄金区间条件
                if pullback_low >= limit_low * (1 - BREAK_LOW_PCT):
                    continue
                if closes[ci] < limit_low * RECLAIM_PCT:
                    continue
                depth = (pullback_close_low - limit_close) / limit_close
                if not (DEPTH_MIN <= depth <= DEPTH_MAX):
                    continue

                best_w = None
                best_dist = float('inf')
                for w in MA_WINDOWS:
                    if np.isnan(mas_all[w][ci]):
                        continue
                    ratio = closes[ci] / mas_all[w][ci]
                    if MA_RANGE[0] <= ratio <= MA_RANGE[1]:
                        dist = abs(ratio - 1.0)
                        if dist < best_dist:
                            best_dist = dist
                            best_w = w
                if best_w is None:
                    continue

                buy_idx = ci + 1
                if buy_idx >= n:
                    continue
                buy_price = bars[buy_idx].open
                if buy_price <= 0:
                    continue

                # 标签
                close_3d = bars[buy_idx + 3].close / buy_price - 1 if buy_idx + 3 < n else np.nan
                close_5d = bars[buy_idx + 5].close / buy_price - 1 if buy_idx + 5 < n else np.nan
                is_success = (close_3d >= 0.03) if not np.isnan(close_3d) else False

                try:
                    feats = extract_features(bars, li, ci, code, mas)
                except Exception:
                    continue

                # 使用真实行业，缺失时用代码前3位fallback
                sector = SECTOR_MAPPING.get(code, code[:3])
                results.append({
                    'code': code, 'board': board, 'year': int(dates[li]),
                    'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                    'ma_window': best_w,
                    'features': np.array([feats[k] for k in FEAT_NAMES]),
                    'is_success': is_success,
                    'close_3d': close_3d, 'close_5d': close_5d,
                    'region': code[:3],  # 保留旧字段用于对比
                    'sector': sector,     # 真实行业
                })
    return results

# ------------------------------------------------------------------
# 1) 扫描训练集和测试集
# ------------------------------------------------------------------
train_signals = scan_gold_signals([2024, 2025])
test_signals = scan_gold_signals([2026])

print(f"\n训练信号: {len(train_signals)} (2024-2025)")
print(f"测试信号: {len(test_signals)} (2026)")

if len(train_signals) < 200 or len(test_signals) < 50:
    print("样本不足，退出")
    sys.exit(0)

# ------------------------------------------------------------------
# 2) 训练专用模型
# ------------------------------------------------------------------
X_train = np.array([s['features'] for s in train_signals])
y_train = np.array([1 if s['is_success'] else 0 for s in train_signals])
X_test = np.array([s['features'] for s in test_signals])
y_test = np.array([1 if s['is_success'] else 0 for s in test_signals])

print(f"训练集正样本率: {y_train.mean():.2%}")
print(f"测试集正样本率: {y_test.mean():.2%}")

train_data = lgb.Dataset(X_train, label=y_train)
val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

params = {
    'objective': 'binary', 'metric': 'auc', 'boosting_type': 'gbdt',
    'learning_rate': 0.05, 'num_leaves': 15, 'max_depth': 4,
    'min_data_in_leaf': 15, 'feature_fraction': 0.8,
    'bagging_fraction': 0.8, 'bagging_freq': 5, 'verbose': -1,
    'is_unbalance': True,
}

model = lgb.train(params, train_data, num_boost_round=500,
                  valid_sets=[val_data],
                  callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=50)])

# 预测
test_scores = model.predict(X_test)
for i, s in enumerate(test_signals):
    s['score'] = float(test_scores[i])

auc = roc_auc_score(y_test, test_scores)
print(f"\n模型验证集AUC: {auc:.4f}")

# 保存模型
with open('data/training/gold_zone_model.pkl', 'wb') as f:
    pickle.dump({'model': model, 'feature_names': FEAT_NAMES}, f)

# ------------------------------------------------------------------
# 3) 加载上证指数（大盘过滤）
# ------------------------------------------------------------------
sh_bars = load_bars('data/cache/sh_000001_day.pkl.gz')
sh_closes = np.array([b.close for b in sh_bars])
sh_ret20 = {}
for i, b in enumerate(sh_bars):
    if i >= 20:
        sh_ret20[str(b.dt.date() if hasattr(b.dt, 'date') else b.dt)] = (b.close / sh_closes[i-20]) - 1

# ------------------------------------------------------------------
# 4) 回测对比
# ------------------------------------------------------------------
def backtest_group(name, signals, use_score=False, score_thresh=0.5, use_market_filter=False, market_thresh=0.0, use_region_filter=False):
    """简化回测：统计胜率、平均收益"""
    filtered = []
    for s in signals:
        # 大盘过滤
        if use_market_filter:
            ret = sh_ret20.get(s['buy_date'], 0.0)
            if ret < market_thresh:
                continue
        # 模型打分过滤
        if use_score:
            if s.get('score', 0) < score_thresh:
                continue
        # 板块集中度过滤
        if use_region_filter:
            # 计算同日同region（前3位代码）的信号数
            pass
        filtered.append(s)

    if not filtered:
        print(f"[{name}] 无信号")
        return

    wins = [s for s in filtered if s['is_success']]
    print(f"[{name}] 信号数:{len(filtered)} 胜率:{len(wins)/len(filtered):.1%} "
          f"3天均收益:{np.mean([s['close_3d'] for s in filtered]):+.2%} "
          f"5天均收益:{np.mean([s['close_5d'] for s in filtered]):+.2%}")

# 基线：纯规则
print(f"\n{'='*70}")
print("优化方向对比")
print(f"{'='*70}")
backtest_group("基线(纯规则)", test_signals)

# 优化1：模型打分
for thresh in [0.5, 0.55, 0.6, 0.65, 0.7]:
    backtest_group(f"模型打分>={thresh}", test_signals, use_score=True, score_thresh=thresh)

# 优化2：大盘过滤（上证20日涨幅>0%）
backtest_group("大盘20日涨幅>0%", test_signals, use_market_filter=True, market_thresh=0.0)
for thresh in [0.5, 0.55, 0.6, 0.65, 0.7]:
    backtest_group(f"模型>={thresh} + 大盘>0%", test_signals, use_score=True, score_thresh=thresh, use_market_filter=True, market_thresh=0.0)

# 优化3A：板块/地区集中度（旧方法：代码前3位）
region_stats = defaultdict(list)
for s in test_signals:
    region_stats[s['buy_date']].append(s['region'])

print(f"\n{'='*70}")
print("旧方法：同地区集中度（代码前3位）")
print(f"{'='*70}")
for min_same_region in [2, 3, 4]:
    filtered = []
    for s in test_signals:
        c = Counter(region_stats.get(s['buy_date'], []))
        if c.get(s['region'], 0) >= min_same_region:
            filtered.append(s)
    backtest_group(f"同地区≥{min_same_region}只", filtered)
    for thresh in [0.6, 0.65]:
        f2 = [s for s in filtered if s.get('score', 0) >= thresh]
        if f2:
            wins = [s for s in f2 if s['is_success']]
            print(f"  叠加模型>={thresh}: 信号数:{len(f2)} 胜率:{len(wins)/len(f2):.1%} "
                  f"3天均收益:{np.mean([s['close_3d'] for s in f2]):+.2%}")

# 优化3B：板块/行业集中度（新方法：真实行业）
sector_stats = defaultdict(list)
for s in test_signals:
    sector_stats[s['buy_date']].append(s['sector'])

# 统计真实行业覆盖率
sector_coverage = sum(1 for s in test_signals if s['sector'] != s['region'])
print(f"\n{'='*70}")
print(f"新方法：同行业集中度（真实行业）- 覆盖度: {sector_coverage}/{len(test_signals)}")
print(f"{'='*70}")
for min_same_sector in [2, 3, 4]:
    filtered = []
    for s in test_signals:
        c = Counter(sector_stats.get(s['buy_date'], []))
        if c.get(s['sector'], 0) >= min_same_sector:
            filtered.append(s)
    backtest_group(f"同行业≥{min_same_sector}只", filtered)
    for thresh in [0.6, 0.65]:
        f2 = [s for s in filtered if s.get('score', 0) >= thresh]
        if f2:
            wins = [s for s in f2 if s['is_success']]
            print(f"  叠加模型>={thresh}: 信号数:{len(f2)} 胜率:{len(wins)/len(f2):.1%} "
                  f"3天均收益:{np.mean([s['close_3d'] for s in f2]):+.2%}")

# 特征重要性
print(f"\n{'='*70}")
print("模型Top10特征重要性")
print(f"{'='*70}")
imp = model.feature_importance(importance_type='gain')
idx = np.argsort(imp)[::-1][:10]
for i in idx:
    print(f"  {FEAT_NAMES[i]}: {imp[i]:.1f}")
