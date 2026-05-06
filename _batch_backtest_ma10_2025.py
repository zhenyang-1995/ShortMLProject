"""
MA10 自适应均线回踩策略 2025年回测
规则: T日收盘后选股, T+1开盘价买入, 持有5天, T+5收盘价卖出
"""
import sys, os, json, pickle, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import numpy as np
from datetime import date
from collections import defaultdict

FEAT_NAMES = [
    'limit_ret', 'limit_vs_ma5', 'limit_vs_ma10', 'limit_vs_ma20', 'limit_vs_ma60',
    'limit_vol_ratio', 'pullback_days', 'pullback_depth', 'max_daily_drop', 'yin_ratio',
    'pullback_vol_ratio', 'close_vs_maX', 'limit_vs_maX', 'close_vs_ma5', 'close_vs_ma10',
    'close_vs_ma20', 'close_vs_ma60', 'close_bar_body', 'close_bar_amp',
    'close_bar_shadow_lower', 'close_bar_shadow_upper', 'close_vol_ratio',
    'close_vol_vs_limit', 'limit_to_close_ret', 'ma5_vs_ma10', 'ma10_vs_ma20',
    'ma20_vs_ma60', 'is_cyb', 'is_kcb', 'ma_window'
]


def get_board(code):
    if code.startswith(('300', '301')): return '创业板'
    if code.startswith(('688', '689')): return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')): return '主板'
    return '其他'


def load_bars(path):
    import gzip
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def compute_ma(closes, window):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma


def is_limit_up(bar, prev_close, code):
    if prev_close <= 0: return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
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
    else:
        max_daily_drop = 0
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


def main():
    # 加载配置
    config_path = 'data/training/rolling_ma_best_config.json'
    if Path(config_path).exists():
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        MA_WINDOW = config['ma_window']
        SCORE_THRESH = config['score_threshold']
        TOP_N = config['top_n']
    else:
        MA_WINDOW = 10
        SCORE_THRESH = 0.70
        TOP_N = 2

    print("=" * 70)
    print(f"MA10 自适应均线回踩策略 2025年回测")
    print(f"配置: MA{MA_WINDOW} + score>={SCORE_THRESH} + TOP{TOP_N}")
    print("=" * 70)

    # 加载模型
    model_file = f'data/training/rolling_ma{MA_WINDOW}_model.pkl'
    with open(model_file, 'rb') as f:
        model_data = pickle.load(f)
        model = model_data['model'] if isinstance(model_data, dict) else model_data
    print(f"[MODEL] 加载: {model_file}")

    # 收集所有股票的所有候选信号
    cache_dir = Path('data/cache')
    all_signals = []
    scanned = 0

    for p in cache_dir.glob('*_day.pkl.gz'):
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        board = get_board(code)
        if board not in ('主板', '创业板', '科创板'):
            continue

        scanned += 1
        if scanned % 1000 == 0:
            print(f"  已扫描 {scanned} 只股票，原始候选 {len(all_signals)} 个...")

        try:
            bars = load_bars(p)
            if len(bars) < 80:
                continue
            recent_amount = sum(b.amount for b in bars[-20:]) / 20
            if recent_amount < 30_000_000:
                continue

            closes = [b.close for b in bars]
            ma = compute_ma(closes, MA_WINDOW)

            # 遍历 2025 年的每个交易日作为 "today"
            for today_idx in range(len(bars)):
                today_date = bars[today_idx].dt.date() if hasattr(bars[today_idx].dt, 'date') else bars[today_idx].dt
                if today_date.year != 2025:
                    continue

                # 检查今天是否在MA附近
                if np.isnan(ma[today_idx]):
                    continue
                price_vs_ma = closes[today_idx] / ma[today_idx]
                if not (0.95 <= price_vs_ma <= 1.03):
                    continue

                # 往前找最近涨停
                for li in range(today_idx - 1, max(19, today_idx - 15), -1):
                    if li < 1:
                        continue
                    limit_bar = bars[li]
                    prev_close = bars[li-1].close
                    if not is_limit_up(limit_bar, prev_close, code):
                        continue
                    # 排除连板
                    if li + 1 < len(bars) and is_limit_up(bars[li+1], limit_bar.close, code):
                        continue

                    # 检查今天是否是最接近MA的回踩日
                    best_idx = None
                    best_dist = float('inf')
                    for ci in range(li + 1, min(li + 11, len(bars))):
                        if np.isnan(ma[ci]):
                            continue
                        dist = abs(closes[ci] / ma[ci] - 1.0)
                        if dist < best_dist and 0.95 <= closes[ci] / ma[ci] <= 1.03:
                            best_dist = dist
                            best_idx = ci

                    if best_idx != today_idx:
                        continue

                    # 预测分数
                    feats = extract_features(bars, li, today_idx, code, MA_WINDOW)
                    X = np.array([[feats[k] for k in FEAT_NAMES]])
                    score = float(model.predict(X)[0])

                    limit_price = bars[li].close
                    limit_date = bars[li].dt.date() if hasattr(bars[li].dt, 'date') else bars[li].dt

                    # 计算 T+1 开盘买入, T+5 收盘卖出的收益
                    ret = None
                    if today_idx + 5 < len(bars):
                        buy_price = bars[today_idx + 1].open
                        sell_price = bars[today_idx + 5].close
                        if buy_price > 0:
                            ret = (sell_price - buy_price) / buy_price * 100

                    all_signals.append({
                        'date': str(today_date),
                        'code': code,
                        'board': board,
                        'score': round(score, 4),
                        'limit_date': str(limit_date),
                        'limit_price': round(limit_price, 2),
                        'ma_price': round(closes[today_idx], 2),
                        'price_vs_ma': round(price_vs_ma, 4),
                        'pullback_days': today_idx - li,
                        'return': round(ret, 2) if ret is not None else None,
                    })

                    break  # 只取最近一个涨停

        except Exception as e:
            pass

    print(f"\n扫描完成: 共 {scanned} 只股票，原始候选 {len(all_signals)} 个")

    # 按日取 TOP N（分数过滤前）
    daily_signals = defaultdict(list)
    for s in all_signals:
        daily_signals[s['date']].append(s)

    # 计算收益（只保留有return数据的）
    final_signals = []
    for date_str, sigs in daily_signals.items():
        # 分数过滤
        filtered = [s for s in sigs if s['score'] >= SCORE_THRESH and s['return'] is not None]
        filtered.sort(key=lambda x: x['score'], reverse=True)
        top = filtered[:TOP_N]
        final_signals.extend(top)

    # 统计
    valid_signals = [s for s in final_signals if s['return'] is not None]
    if not valid_signals:
        print("\n无有效信号")
        return

    rets = [s['return'] for s in valid_signals]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]

    avg_ret = np.mean(rets)
    win_rate = len(wins) / len(rets) * 100
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')

    # 按日统计
    daily_rets = []
    for date_str, sigs in daily_signals.items():
        filtered = [s for s in sigs if s['score'] >= SCORE_THRESH and s['return'] is not None]
        filtered.sort(key=lambda x: x['score'], reverse=True)
        top = filtered[:TOP_N]
        if top:
            daily_rets.append(np.mean([s['return'] for s in top]))

    daily_std = np.std(daily_rets) if len(daily_rets) > 1 else 0
    sharpe = (np.mean(daily_rets) / daily_std * np.sqrt(252)) if daily_std > 0 else 0

    # 累计收益
    cumulative_simple = sum(daily_rets)
    cumulative_compound = 1.0
    for dr in daily_rets:
        cumulative_compound *= (1 + dr / 100)
    cumulative_compound = (cumulative_compound - 1) * 100

    # 最大回撤
    equity = [1.0]
    for dr in daily_rets:
        equity.append(equity[-1] * (1 + dr / 100))
    peak = equity[0]
    max_dd = 0
    for e in equity:
        if e > peak:
            peak = e
        dd = (peak - e) / peak * 100
        if dd > max_dd:
            max_dd = dd

    print(f"\n{'='*70}")
    print("MA10 自适应均线回踩策略 2025年回测结果")
    print(f"{'='*70}")
    print(f"  原始候选总数:    {len(all_signals)}")
    print(f"  过线信号数:      {len(valid_signals)}")
    print(f"  有信号交易日:    {len(daily_rets)} / 243")
    print(f"  胜率:            {win_rate:.1f}% ({len(wins)}胜 / {len(losses)}负)")
    print(f"  单信号平均收益:  {avg_ret:+.2f}%")
    print(f"  平均盈利:        +{avg_win:.2f}%")
    print(f"  平均亏损:        {avg_loss:.2f}%")
    print(f"  盈亏比:          {win_loss_ratio:.2f}")
    print(f"  最大单笔盈利:    +{max(rets):.2f}%")
    print(f"  最大单笔亏损:    {min(rets):.2f}%")
    print(f"  ──────────────────────────────────────")
    print(f"  日均收益:        {np.mean(daily_rets):+.2f}%")
    print(f"  日收益标准差:    {daily_std:.2f}%")
    print(f"  夏普比率(年化):  {sharpe:.2f}")
    print(f"  最大回撤:        {max_dd:.2f}%")
    print(f"  ──────────────────────────────────────")
    print(f"  累计收益(复利):  {cumulative_compound:+.2f}%")
    print(f"  累计收益(简单):  {cumulative_simple:+.2f}%")

    # 月度统计
    monthly = defaultdict(lambda: defaultdict(list))
    for s in valid_signals:
        month = s['date'][:7]
        monthly[month][s['date']].append(s['return'])

    print(f"  月度统计:")
    for month in sorted(monthly.keys()):
        days = monthly[month]
        day_rets = [np.mean(v) for v in days.values()]
        month_signals = sum(len(v) for v in days.values())
        print(f"    {month}: {len(days)}个交易日, {month_signals}信号, 月收益={sum(day_rets):+.2f}%")

    # 保存结果
    output_path = Path("experiments/results/batch_backtest_ma10_2025.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'signals': valid_signals,
            'summary': {
                'total_signals': len(valid_signals),
                'win_rate': win_rate,
                'avg_ret': avg_ret,
                'daily_ret': np.mean(daily_rets),
                'sharpe': sharpe,
                'max_dd': max_dd,
                'cumulative_compound': cumulative_compound,
                'cumulative_simple': cumulative_simple,
            }
        }, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVE] 详细结果已保存: {output_path}")


if __name__ == '__main__':
    main()
