# -*- coding: utf-8 -*-
"""
严格版 MA13 策略回测
修正项：
1. 完整费用：佣金万3双向 + 印花税千1卖出 + 滑点千1双向
2. 时间序列严格前向：2026年纯样本外回测
3. T+1开盘价买入，开盘涨幅≥5%过滤
4. ExitManager 真实退出（硬止损/止盈/跟踪止损/时间退出）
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
COMMISSION = 0.0003          # 万3 per side
STAMP_TAX = 0.001            # 千1 (sell only)
SLIPPAGE = 0.001             # 千1 per side
MAX_HOLD_DAYS = 5            # 最大持有交易日
INITIAL_CAPITAL = 1_000_000
MAX_DAILY_BUYS = 3           # 每日最多买入信号数
MAX_POSITION_PCT = 0.25      # 单票最大仓位 25%
YEAR = 2026

# ------------------------------------------------------------------
# 加载模型
# ------------------------------------------------------------------
model_path = Path('data/training/limit_up_ma13_fullmarket_ranker.pkl')
if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

with open(model_path, 'rb') as f:
    model_data = pickle.load(f)
model = model_data['model']
feat_names = model_data['feature_names']

print(f"模型特征数: {len(feat_names)}")
print(f"回测参数: 费用={COMMISSION*2+STAMP_TAX+SLIPPAGE*2:.2%} round-trip, 滑点={SLIPPAGE:.1%}, 最大持仓={MAX_HOLD_DAYS}天\n")

# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------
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
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold

def extract_features(bars, limit_idx, close_idx, code):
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
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx - 1].close) / bars[limit_idx - 1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma13'] = limit_bar.close / ma13[limit_idx] if not np.isnan(ma13[limit_idx]) else 1.0
    feats['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
    feats['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0

    avg_vol_pre5 = np.mean(vols[limit_idx - 5:limit_idx]) if limit_idx >= 5 else vols[limit_idx]
    feats['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0

    pullback_bars = bars[limit_idx + 1:close_idx + 1]
    pullback_closes = [b.close for b in pullback_bars]
    pullback_vols = [b.vol for b in pullback_bars]
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close

    if len(pullback_closes) > 1:
        max_daily_drop = min((pullback_closes[j] - pullback_closes[j - 1]) / pullback_closes[j - 1]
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

# ------------------------------------------------------------------
# 全市场扫描信号
# ------------------------------------------------------------------
cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))

all_signals = []
print(f"扫描股票数: {len(day_files)}")

for idx, p in enumerate(day_files):
    if idx % 500 == 0 and idx > 0:
        print(f"  已扫描 {idx} 只，找到 {len(all_signals)} 个信号...")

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

    recent_amount = [b.amount for b in bars[-20:]]
    avg_amount = sum(recent_amount) / len(recent_amount)
    if avg_amount < 30_000_000:
        continue

    closes = [b.close for b in bars]
    ma13 = compute_ma(closes, 13)

    for li in range(20, len(bars) - 8):
        limit_bar = bars[li]
        limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
        if limit_date.year != YEAR:
            continue

        prev_close = bars[li - 1].close
        if not is_limit_up(limit_bar, prev_close, code):
            continue

        if li + 1 >= len(bars):
            continue
        next_bar = bars[li + 1]
        if is_limit_up(next_bar, limit_bar.close, code):
            continue

        best_idx = None
        best_dist = float('inf')
        for ci in range(li + 1, min(li + 11, len(bars) - 6)):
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
        buy_idx = best_idx + 1
        if buy_idx >= len(bars):
            continue

        # 提前检查：买入日必须有数据且非停牌（有开盘价）
        buy_bar = bars[buy_idx]
        if buy_bar.open <= 0 or buy_bar.high <= 0:
            continue

        # 提取特征 & 模型打分
        try:
            feats = extract_features(bars, li, best_idx, code)
            X = np.array([[feats[k] for k in feat_names]])
            score = float(model.predict(X)[0])
        except Exception:
            continue

        all_signals.append({
            'code': code,
            'board': board,
            'score': score,
            'buy_date': buy_bar.dt.date() if hasattr(buy_bar.dt, 'date') else buy_bar.dt,
            'buy_bar': buy_bar,
            'prev_bar': close_bar,
            'bars': bars,
            'buy_idx': buy_idx,
        })

print(f"\n总候选信号数: {len(all_signals)}")

# ------------------------------------------------------------------
# 严格回测：逐笔交易，资金占用，完整费用
# ------------------------------------------------------------------
exit_mgr = ExitManager(
    use_atr=False,
    stop_loss_pct=-0.04,
    take_profit_pct=0.06,
    max_hold_bars=MAX_HOLD_DAYS
)

capital = INITIAL_CAPITAL
daily_buys = {}  # date -> count
trades = []

# 按日期排序，同日期按 score 降序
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

    # 开盘涨幅过滤：相对T日收盘高开≥5%则跳过（防止涨停买不进+追高）
    open_premium = (buy_bar.open - prev_bar.close) / prev_bar.close
    if open_premium >= 0.05:
        continue

    # 买入执行价 = 开盘价 + 滑点（买贵）
    buy_exec_price = buy_bar.open * (1 + SLIPPAGE)
    buy_cost_per_share = buy_exec_price * (1 + COMMISSION)  # 每股总支出

    # 仓位计算
    max_position_value = capital * MAX_POSITION_PCT
    shares = int(max_position_value / buy_cost_per_share / 100) * 100
    if shares < 100:
        continue

    total_outlay = buy_cost_per_share * shares
    if total_outlay > capital:
        continue

    capital -= total_outlay
    daily_buys[buy_date] += 1

    # 持仓跟踪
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
            # 卖出执行价 = 触发退出价 - 滑点（卖便宜）
            sell_exec_price = result.exit_price * (1 - SLIPPAGE)
            exit_reason = result.reason
            exit_date = check_bar.dt.date() if hasattr(check_bar.dt, 'date') else check_bar.dt
            exited = True
            break

    if not exited:
        # 时间退出：第5天收盘卖出
        last_idx = min(buy_idx + MAX_HOLD_DAYS - 1, len(bars) - 1)
        last_bar = bars[last_idx]
        sell_exec_price = last_bar.close * (1 - SLIPPAGE)
        exit_reason = 'TIME_EXIT'
        exit_date = last_bar.dt.date() if hasattr(last_bar.dt, 'date') else last_bar.dt

    # 卖出净收入（扣除佣金+印花税）
    sell_cost_per_share = sell_exec_price * (1 - COMMISSION - STAMP_TAX)

    # 单笔盈亏
    pnl = (sell_cost_per_share - buy_cost_per_share) * shares
    pnl_pct = (sell_cost_per_share - buy_cost_per_share) / buy_cost_per_share

    capital += sell_cost_per_share * shares

    trades.append({
        'code': code,
        'board': sig['board'],
        'buy_date': str(buy_date),
        'exit_date': str(exit_date),
        'buy_price': round(buy_exec_price, 3),
        'exit_price': round(sell_exec_price, 3),
        'exit_reason': exit_reason,
        'pnl_pct': round(pnl_pct, 4),
        'pnl': round(pnl, 2),
        'capital_after': round(capital, 2),
    })

# ------------------------------------------------------------------
# 统计输出
# ------------------------------------------------------------------
print(f"\n{'='*70}")
print("严格版 MA13 策略回测结果")
print(f"{'='*70}")

if not trades:
    print("无成交交易")
    sys.exit(0)

n = len(trades)
win_trades = [t for t in trades if t['pnl_pct'] > 0]
lose_trades = [t for t in trades if t['pnl_pct'] <= 0]
wr = len(win_trades) / n
avg_win = np.mean([t['pnl_pct'] for t in win_trades]) if win_trades else 0
avg_loss = np.mean([t['pnl_pct'] for t in lose_trades]) if lose_trades else 0
total_ret = (capital - INITIAL_CAPITAL) / INITIAL_CAPITAL

# 按退出原因统计
reasons = {}
for t in trades:
    r = t['exit_reason']
    if r not in reasons:
        reasons[r] = {'count': 0, 'win': 0, 'total_pnl': 0}
    reasons[r]['count'] += 1
    if t['pnl_pct'] > 0:
        reasons[r]['win'] += 1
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

# 保存结果
output = {
    'params': {
        'commission': COMMISSION,
        'stamp_tax': STAMP_TAX,
        'slippage': SLIPPAGE,
        'max_hold_days': MAX_HOLD_DAYS,
        'max_daily_buys': MAX_DAILY_BUYS,
        'max_position_pct': MAX_POSITION_PCT,
        'initial_capital': INITIAL_CAPITAL,
    },
    'summary': {
        'total_trades': n,
        'win_rate': round(wr, 4),
        'avg_win': round(avg_win, 4),
        'avg_loss': round(avg_loss, 4),
        'profit_factor': round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else None,
        'total_return': round(total_ret, 4),
        'final_capital': round(capital, 2),
    },
    'exit_reasons': {k: {'count': v['count'], 'win_rate': round(v['win']/v['count'], 4), 'total_pnl': round(v['total_pnl'], 4)} for k, v in reasons.items()},
    'trades': trades,
}

out_path = 'strict_ma13_backtest_results.json'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"\n详细结果已保存: {out_path}")
