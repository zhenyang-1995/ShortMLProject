# -*- coding: utf-8 -*-
"""
严格版 MA13 策略回测（优化版）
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
COMMISSION = 0.0003
STAMP_TAX = 0.001
SLIPPAGE = 0.001
MAX_HOLD_DAYS = 5
INITIAL_CAPITAL = 1_000_000
MAX_DAILY_BUYS = 3
MAX_POSITION_PCT = 0.25
YEAR = 2026

# ------------------------------------------------------------------
# 加载模型
# ------------------------------------------------------------------
with open('data/training/limit_up_ma13_fullmarket_ranker.pkl', 'rb') as f:
    model_data = pickle.load(f)
model = model_data['model']
feat_names = model_data['feature_names']

print(f"模型特征数: {len(feat_names)}")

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
        threshold = 0.19
        mask = (ret >= threshold) & ~((ret >= 0.09) & (ret < 0.13))
    else:
        threshold = 0.095
        mask = ret >= threshold
    return mask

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
# 全市场扫描信号
# ------------------------------------------------------------------
cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))
print(f"扫描股票数: {len(day_files)}")

candidates = []  # list of (feats_dict, code, board, buy_idx, bars)

for idx, p in enumerate(day_files):
    if idx % 1000 == 0 and idx > 0:
        print(f"  已扫描 {idx} 只，候选 {len(candidates)} ...")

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

    # 快速过滤：检查是否有2026年数据
    dates = np.array([b.dt.year if hasattr(b.dt, 'year') else b.dt for b in bars])
    if not np.any(dates == YEAR):
        continue

    # 活跃度过滤
    recent_amount = np.array([b.amount for b in bars[-20:]])
    if np.mean(recent_amount) < 30_000_000:
        continue

    closes = np.array([b.close for b in bars], dtype=float)
    vols = np.array([b.vol for b in bars], dtype=float)
    n = len(bars)

    # 计算均线
    def ma_vec(arr, w):
        c = np.cumsum(arr, dtype=float)
        c[w:] = c[w:] - c[:-w]
        out = np.full_like(arr, np.nan)
        out[w-1:] = c[w-1:] / w
        return out

    ma5 = ma_vec(closes, 5)
    ma10 = ma_vec(closes, 10)
    ma13 = ma_vec(closes, 13)
    ma20 = ma_vec(closes, 20)
    ma60 = ma_vec(closes, 60)
    mas = (ma5, ma10, ma13, ma20, ma60)

    # 涨停检测（向量化）
    prev_closes = np.roll(closes, 1)
    prev_closes[0] = closes[0]
    limit_mask = is_limit_up_arr(closes, prev_closes, code)

    # 只关注2026年且有足够后续数据的区间
    for li in range(20, n - 8):
        if dates[li] != YEAR or not limit_mask[li]:
            continue
        if li + 1 < n and limit_mask[li + 1]:
            continue  # 连板跳过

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
        if buy_idx >= n or bars[buy_idx].open <= 0:
            continue

        try:
            feats = extract_features_fast(bars, li, best_idx, code, mas)
        except Exception:
            continue

        candidates.append((feats, code, board, buy_idx, bars))

print(f"\n总候选信号数: {len(candidates)}")

# ------------------------------------------------------------------
# 批量模型预测
# ------------------------------------------------------------------
if not candidates:
    print("无候选信号")
    sys.exit(0)

X = np.array([[c[0][k] for k in feat_names] for c in candidates])
scores = model.predict(X)

all_signals = []
for i, (feats, code, board, buy_idx, bars) in enumerate(candidates):
    all_signals.append({
        'code': code,
        'board': board,
        'score': float(scores[i]),
        'buy_date': bars[buy_idx].dt.date() if hasattr(bars[buy_idx].dt, 'date') else bars[buy_idx].dt,
        'buy_bar': bars[buy_idx],
        'prev_bar': bars[buy_idx - 1],
        'bars': bars,
        'buy_idx': buy_idx,
    })

# ------------------------------------------------------------------
# 严格回测
# ------------------------------------------------------------------
exit_mgr = ExitManager(use_atr=False, stop_loss_pct=-0.04, take_profit_pct=0.06, max_hold_bars=MAX_HOLD_DAYS)

capital = INITIAL_CAPITAL
daily_buys = {}
trades = []

all_signals.sort(key=lambda x: (x['buy_date'], -x['score']))

for sig in all_signals:
    buy_date = sig['buy_date']
    if buy_date not in daily_buys:
        daily_buys[buy_date] = 0
    if daily_buys[buy_date] >= MAX_DAILY_BUYS:
        continue

    buy_bar = sig['buy_bar']
    prev_bar = sig['prev_bar']
    bars = sig['bars']
    buy_idx = sig['buy_idx']
    code = sig['code']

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
    exit_date = None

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
            exit_date = check_bar.dt.date() if hasattr(check_bar.dt, 'date') else check_bar.dt
            exited = True
            break

    if not exited:
        last_idx = min(buy_idx + MAX_HOLD_DAYS - 1, len(bars) - 1)
        last_bar = bars[last_idx]
        sell_exec_price = last_bar.close * (1 - SLIPPAGE)
        exit_reason = 'TIME_EXIT'
        exit_date = last_bar.dt.date() if hasattr(last_bar.dt, 'date') else last_bar.dt

    sell_cost_per_share = sell_exec_price * (1 - COMMISSION - STAMP_TAX)
    pnl = (sell_cost_per_share - buy_cost_per_share) * shares
    pnl_pct = (sell_cost_per_share - buy_cost_per_share) / buy_cost_per_share
    capital += sell_cost_per_share * shares

    trades.append({
        'code': code, 'board': sig['board'],
        'buy_date': str(buy_date), 'exit_date': str(exit_date),
        'buy_price': round(buy_exec_price, 3), 'exit_price': round(sell_exec_price, 3),
        'exit_reason': exit_reason, 'pnl_pct': round(pnl_pct, 4),
        'pnl': round(pnl, 2), 'capital_after': round(capital, 2),
    })

# ------------------------------------------------------------------
# 统计
# ------------------------------------------------------------------
print(f"\n{'='*70}")
print("严格版 MA13 策略回测结果")
print(f"{'='*70}")

n = len(trades)
win_trades = [t for t in trades if t['pnl_pct'] > 0]
lose_trades = [t for t in trades if t['pnl_pct'] <= 0]
wr = len(win_trades) / n if n > 0 else 0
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

print(f"\n{'退出原因统计':=^70}")
print(f"{'原因':<15} {'笔数':>6} {'胜率':>8} {'总盈亏':>10}")
for r, s in sorted(reasons.items(), key=lambda x: -x[1]['count']):
    wr_r = s['win'] / s['count']
    print(f"{r:<15} {s['count']:>6} {wr_r:>7.1%} {s['total_pnl']:>+9.2%}")

output = {
    'params': {'commission': COMMISSION, 'stamp_tax': STAMP_TAX, 'slippage': SLIPPAGE,
               'max_hold_days': MAX_HOLD_DAYS, 'max_daily_buys': MAX_DAILY_BUYS,
               'max_position_pct': MAX_POSITION_PCT, 'initial_capital': INITIAL_CAPITAL},
    'summary': {'total_trades': n, 'win_rate': round(wr, 4), 'avg_win': round(avg_win, 4),
                'avg_loss': round(avg_loss, 4),
                'profit_factor': round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else None,
                'total_return': round(total_ret, 4), 'final_capital': round(capital, 2)},
    'exit_reasons': {k: {'count': v['count'], 'win_rate': round(v['win']/v['count'], 4),
                         'total_pnl': round(v['total_pnl'], 4)} for k, v in reasons.items()},
    'trades': trades,
}
out_path = 'strict_ma13_backtest_results.json'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\n结果已保存: {out_path}")
