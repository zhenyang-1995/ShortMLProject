# -*- coding: utf-8 -*-
"""
严格时间序列 MA13 模型重训练 + 2026年样本外回测
训练集：2023-2024年信号
验证集：2025年信号（用于 early stopping）
回测：2026年纯样本外
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from datetime import date
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from data.tdx_parser import Bar
from backtest.exit_manager import ExitManager

# ------------------------------------------------------------------
# 参数
# ------------------------------------------------------------------
TRAIN_YEARS = (2023, 2024)
VAL_YEAR = 2025
TEST_YEAR = 2026

COMMISSION = 0.0003
STAMP_TAX = 0.001
SLIPPAGE = 0.001
MAX_HOLD_DAYS = 5
INITIAL_CAPITAL = 1_000_000
MAX_DAILY_BUYS = 3
MAX_POSITION_PCT = 0.25

# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------
def get_board(code):
    if code.startswith(('300', '301')): return '创业板'
    if code.startswith(('688', '689')): return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')): return '主板'
    return '其他'

def is_limit_up_arr(close_arr, prev_close_arr, code):
    ret = (close_arr - prev_close_arr) / prev_close_arr
    if code.startswith(('300', '301', '688', '689')):
        mask = (ret >= 0.19) & ~((ret >= 0.09) & (ret < 0.13))
    else:
        mask = ret >= 0.095
    return mask

def ma_vec(arr, w):
    c = np.cumsum(arr, dtype=float)
    c[w:] = c[w:] - c[:-w]
    out = np.full_like(arr, np.nan)
    out[w-1:] = c[w-1:] / w
    return out

def extract_features_fast(bars, limit_idx, close_idx, code, mas):
    ma5, ma10, ma13, ma20, ma60 = mas
    limit_bar = bars[limit_idx]
    close_bar = bars[close_idx]
    closes = np.array([b.close for b in bars])
    vols = np.array([b.vol for b in bars], dtype=float)

    avg_vol_pre5 = np.mean(vols[max(0, limit_idx-5):limit_idx]) if limit_idx > 0 else vols[limit_idx]
    pullback_bars = bars[limit_idx+1:close_idx+1]
    pullback_closes = np.array([b.close for b in pullback_bars])
    pullback_vols = np.array([b.vol for b in pullback_bars], dtype=float)

    feats = {}
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx-1].close) / bars[limit_idx-1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma13'] = limit_bar.close / ma13[limit_idx] if not np.isnan(ma13[limit_idx]) else 1.0
    feats['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
    feats['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0
    feats['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    feats['pullback_days'] = close_idx - limit_idx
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

# ------------------------------------------------------------------
# 扫描信号并生成样本
# ------------------------------------------------------------------
def scan_signals_for_years(years, label_mode=True):
    """
    扫描指定年份的信号。
    label_mode=True 时，计算 is_success 标签（需要未来5天数据）。
    """
    cache_dir = Path('data/cache')
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    samples = []
    feat_names = None

    print(f"扫描 {years} 年份的信号...")
    for idx, p in enumerate(day_files):
        if idx % 1000 == 0 and idx > 0:
            print(f"  已扫描 {idx} 只，样本 {len(samples)} ...")

        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        board = get_board(code)
        if board not in ('主板', '创业板', '科创板'):
            continue

        try:
            bars = pickle.load(gzip.open(p, 'rb'))
        except Exception:
            continue
        if len(bars) < 80:
            continue

        # 快速过滤：检查是否包含目标年份
        dates = np.array([b.dt.year if hasattr(b.dt, 'year') else int(str(b.dt)[:4]) for b in bars])
        if not any(np.any(dates == y) for y in years):
            continue

        # 活跃度过滤（用目标年份前20日或最近20日）
        recent_amount = np.array([b.amount for b in bars[-20:]])
        if np.mean(recent_amount) < 30_000_000:
            continue

        closes = np.array([b.close for b in bars], dtype=float)
        n = len(bars)

        ma5 = ma_vec(closes, 5)
        ma10 = ma_vec(closes, 10)
        ma13 = ma_vec(closes, 13)
        ma20 = ma_vec(closes, 20)
        ma60 = ma_vec(closes, 60)
        mas = (ma5, ma10, ma13, ma20, ma60)

        prev_closes = np.roll(closes, 1)
        prev_closes[0] = closes[0]
        limit_mask = is_limit_up_arr(closes, prev_closes, code)

        for li in range(20, n - 8):
            if dates[li] not in years or not limit_mask[li]:
                continue
            if li + 1 < n and limit_mask[li + 1]:
                continue

            best_idx = None
            best_dist = float('inf')
            for ci in range(li + 1, min(li + 11, n - 6)):
                if np.isnan(ma13[ci]):
                    continue
                ratio = closes[ci] / ma13[ci]
                if 0.93 <= ratio <= 1.07:
                    dist = abs(ratio - 1.0)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = ci

            if best_idx is None:
                continue

            buy_idx = best_idx + 1
            if buy_idx >= n:
                continue

            # 如果是标签模式，需要未来5天数据
            if label_mode:
                future_end = buy_idx + 5
                if future_end >= n:
                    continue
                buy_price = bars[buy_idx].open
                future_bars = bars[buy_idx+1:future_end+1]
                max_ret_5d = max(b.high for b in future_bars) / buy_price - 1
                ret_3d_close = bars[buy_idx+3].close / buy_price - 1
                is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
            else:
                is_success = None

            try:
                feats = extract_features_fast(bars, li, best_idx, code, mas)
                if feat_names is None:
                    feat_names = list(feats.keys())
                sample = {
                    'code': code,
                    'board': board,
                    'year': int(dates[li]),
                    'limit_date': str(bars[li].dt.date() if hasattr(bars[li].dt, 'date') else bars[li].dt),
                    'close_date': str(bars[best_idx].dt.date() if hasattr(bars[best_idx].dt, 'date') else bars[best_idx].dt),
                    'buy_date': str(bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt),
                    'features': [feats[k] for k in feat_names],
                    'is_success': is_success,
                }
                samples.append(sample)
            except Exception:
                continue

    return samples, feat_names

# ------------------------------------------------------------------
# 1) 生成训练/验证样本
# ------------------------------------------------------------------
train_samples, feat_names = scan_signals_for_years(TRAIN_YEARS, label_mode=True)
val_samples, _ = scan_signals_for_years((VAL_YEAR,), label_mode=True)

print(f"\n训练样本: {len(train_samples)}")
print(f"验证样本: {len(val_samples)}")

if len(train_samples) < 100 or len(val_samples) < 50:
    print("样本不足，无法训练")
    sys.exit(1)

# 划分 X, y
X_train = np.array([s['features'] for s in train_samples])
y_train = np.array([1 if s['is_success'] else 0 for s in train_samples])
X_val = np.array([s['features'] for s in val_samples])
y_val = np.array([1 if s['is_success'] else 0 for s in val_samples])

print(f"训练集正样本率: {y_train.mean():.2%}")
print(f"验证集正样本率: {y_val.mean():.2%}")

# ------------------------------------------------------------------
# 2) 训练模型（严格时间序列，无shuffle）
# ------------------------------------------------------------------
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

print("\n=== 开始训练 ===")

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
    'is_unbalance': True,
}

model = lgb.train(
    params,
    train_data,
    num_boost_round=500,
    valid_sets=[train_data, val_data],
    valid_names=['train', 'val'],
    callbacks=[lgb.early_stopping(stopping_rounds=50), lgb.log_evaluation(period=50)]
)

# 评估
val_pred = model.predict(X_val, num_iteration=model.best_iteration)
val_pred_binary = (val_pred >= 0.5).astype(int)

print(f"\n=== 验证集性能 ===")
print(f"AUC: {roc_auc_score(y_val, val_pred):.4f}")
print(f"Accuracy: {accuracy_score(y_val, val_pred_binary):.4f}")
print(f"F1: {f1_score(y_val, val_pred_binary):.4f}")

# 保存模型
model_output = {
    'model': model,
    'feature_names': feat_names,
    'params': params,
    'best_iteration': model.best_iteration,
}
with open('data/training/ma13_strict_timeseries.pkl', 'wb') as f:
    pickle.dump(model_output, f)
print("模型已保存: data/training/ma13_strict_timeseries.pkl")

# ------------------------------------------------------------------
# 3) 2026年严格回测
# ------------------------------------------------------------------
print("\n=== 2026年严格回测 ===")

test_signals, _ = scan_signals_for_years((TEST_YEAR,), label_mode=False)
print(f"2026年候选信号: {len(test_signals)}")

if not test_signals:
    print("无2026年信号")
    sys.exit(0)

# 批量预测
X_test = np.array([s['features'] for s in test_signals])
scores = model.predict(X_test, num_iteration=model.best_iteration)

for i, sig in enumerate(test_signals):
    sig['score'] = float(scores[i])

# 严格回测（与 _strict_ma13_backtest_fast.py 相同逻辑）
exit_mgr = ExitManager(use_atr=False, stop_loss_pct=-0.04, take_profit_pct=0.06, max_hold_bars=MAX_HOLD_DAYS)

capital = INITIAL_CAPITAL
daily_buys = {}
trades = []

all_signals = sorted(test_signals, key=lambda x: (x['buy_date'], -x['score']))

for sig in all_signals:
    buy_date = sig['buy_date']
    if buy_date not in daily_buys:
        daily_buys[buy_date] = 0
    if daily_buys[buy_date] >= MAX_DAILY_BUYS:
        continue

    # 需要加载该股票的bars来执行回测
    # 简化：因为我们扫描时已经知道code，但需要重新加载bars（或者把bars也存下来）
    # 为了避免内存爆炸，我们这里只存储了索引信息，需要重新加载bars
    code = sig['code']
    p = Path(f"data/cache/{'sh' if code.startswith('6') else 'sz'}_{code}_day.pkl.gz")
    if not p.exists():
        p = Path(f"data/cache/sh_{code}_day.pkl.gz")
    if not p.exists():
        p = Path(f"data/cache/sz_{code}_day.pkl.gz")
    if not p.exists():
        continue

    try:
        bars = pickle.load(gzip.open(p, 'rb'))
    except Exception:
        continue

    # 找到 buy_idx
    buy_idx = None
    prev_idx = None
    for i, b in enumerate(bars):
        bd = str(b.dt.date() if hasattr(b.dt, 'date') else b.dt)
        if bd == sig['buy_date']:
            buy_idx = i
            prev_idx = i - 1
            break
    if buy_idx is None or prev_idx is None or prev_idx < 0:
        continue

    buy_bar = bars[buy_idx]
    prev_bar = bars[prev_idx]

    if buy_bar.open <= 0:
        continue

    open_premium = (buy_bar.open - prev_bar.close) / prev_bar.close
    if open_premium >= 0.05:
        continue

    buy_exec_price = buy_bar.open * (1 + SLIPPAGE)
    buy_cost_per_share = buy_exec_price * (1 + COMMISSION)

    max_position_value = capital * MAX_POSITION_PCT
    shares = int(max_position_value / buy_cost_per_share / 100) * 100
    if shares < 100:
        continue

    total_outlay = buy_cost_per_share * shares
    if total_outlay > capital:
        continue

    capital -= total_outlay
    daily_buys[buy_date] += 1

    highest_price = buy_exec_price
    exited = False
    exit_reason = ''

    for day_offset in range(0, MAX_HOLD_DAYS):
        check_idx = buy_idx + day_offset
        if check_idx >= len(bars):
            break
        check_bar = bars[check_idx]

        result = exit_mgr.check_exit_daily(
            entry_price=buy_exec_price,
            daily_bar_high=check_bar.high,
            daily_bar_low=check_bar.low,
            daily_bar_close=check_bar.close,
            highest_price=highest_price,
            atr_pct=0.02
        )
        highest_price = max(highest_price, check_bar.high)

        if result.exited:
            sell_exec_price = result.exit_price * (1 - SLIPPAGE)
            exit_reason = result.reason
            exited = True
            break

    if not exited:
        last_idx = min(buy_idx + MAX_HOLD_DAYS - 1, len(bars) - 1)
        last_bar = bars[last_idx]
        sell_exec_price = last_bar.close * (1 - SLIPPAGE)
        exit_reason = 'TIME_EXIT'

    sell_cost_per_share = sell_exec_price * (1 - COMMISSION - STAMP_TAX)
    pnl = (sell_cost_per_share - buy_cost_per_share) * shares
    pnl_pct = (sell_cost_per_share - buy_cost_per_share) / buy_cost_per_share
    capital += sell_cost_per_share * shares

    trades.append({
        'code': code, 'buy_date': buy_date, 'exit_reason': exit_reason,
        'pnl_pct': round(pnl_pct, 4), 'pnl': round(pnl, 2),
    })

# ------------------------------------------------------------------
# 统计
# ------------------------------------------------------------------
print(f"\n{'='*70}")
print("严格版 MA13 策略回测结果（新模型，2026年样本外）")
print(f"{'='*70}")

n = len(trades)
if n == 0:
    print("无成交")
    sys.exit(0)

win_trades = [t for t in trades if t['pnl_pct'] > 0]
lose_trades = [t for t in trades if t['pnl_pct'] <= 0]
wr = len(win_trades) / n
avg_win = np.mean([t['pnl_pct'] for t in win_trades]) if win_trades else 0
avg_loss = np.mean([t['pnl_pct'] for t in lose_trades]) if lose_trades else 0
total_ret = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL

reasons = {}
for t in trades:
    r = t['exit_reason']
    if r not in reasons:
        reasons[r] = {'count': 0, 'win': 0, 'total_pnl': 0}
    reasons[r]['count'] += 1
    if t['pnl_pct'] > 0: reasons[r]['win'] += 1
    reasons[r]['total_pnl'] += t['pnl_pct']

print(f"\n总交易数:     {n}")
print(f"胜率:         {wr:.2%}")
print(f"平均盈利:     {avg_win:.2%}")
print(f"平均亏损:     {avg_loss:.2%}")
print(f"盈亏比:       {abs(avg_win/avg_loss):.2f}" if avg_loss != 0 else "盈亏比: N/A")
print(f"总收益率:     {total_ret:.2%}")
print(f"初始资金:     {INITIAL_CAPITAL:,.0f}")
print(f"最终资金:     {capital:,.2f}")

print(f"\n退出原因统计:")
for r, s in sorted(reasons.items(), key=lambda x: -x[1]['count']):
    wr_r = s['win'] / s['count']
    print(f"  {r}: {s['count']}笔, 胜率={wr_r:.1%}, 总盈亏={s['total_pnl']:+.2%}")

# 对比旧模型
print(f"\n{'='*70}")
print("新旧模型对比")
print(f"{'='*70}")
print(f"旧模型（泄露）: 200笔, 胜率81.5%, 收益+320%")
print(f"新模型（严格）: {n}笔, 胜率{wr:.1%}, 收益{total_ret:+.1%}")
