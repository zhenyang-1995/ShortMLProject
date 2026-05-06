"""
Baseline FM+ML 2025年回测脚本 (新模型 ranker_clean_2025.pkl)
对比四种策略：none, a, b, ab
回测规则：T日收盘后选股，T+1日开盘价买入，持有5天卖出
"""
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')

import json
import numpy as np
from datetime import date
from pathlib import Path
from collections import defaultdict

from experiments.daily_selector import (
    load_all_market_data,
    FusionScorer, MarketRiskGuard, DynamicPoolBuilder,
    POOL_CONFIG, MODEL_PATH, MIN_CANDIDATES, MIN_SCORE_THRESHOLD,
)


def find_trading_dates(all_day_bars, year=2025):
    dates = set()
    for bars in all_day_bars.values():
        for b in bars:
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d.year == year:
                dates.add(d)
    return sorted(dates)


def compute_signal_return(bars, t_date, hold_days=5):
    idx = None
    for i, b in enumerate(bars):
        bd = b.dt.date() if hasattr(b.dt, 'date') else b.dt
        if bd == t_date:
            idx = i
            break
    if idx is None or idx + hold_days >= len(bars):
        return None, None, None
    buy_price = bars[idx + 1].open
    sell_price = bars[idx + hold_days].close
    if buy_price <= 0:
        return None, None, None
    return buy_price, sell_price, (sell_price - buy_price) / buy_price


def backtest_single_day(all_day_bars, t_date, scorer, risk_guard, pool_builder, filter_mode):
    risk = risk_guard.analyze(all_day_bars, t_date)
    market_score = risk['market_score']
    max_positions = risk['max_positions']
    
    pool = pool_builder.build_pool(all_day_bars, t_date)
    if len(pool) < MIN_CANDIDATES:
        return []
    
    ranked = scorer.score_pool(all_day_bars, t_date, pool, market_score, filter_mode=filter_mode)
    if not ranked:
        return []
    
    if ranked[0]['score'] < MIN_SCORE_THRESHOLD or max_positions <= 0:
        return []
    
    signals = []
    for item in ranked[:max_positions]:
        code = item['code']
        bars = all_day_bars.get(code)
        if not bars:
            continue
        buy_price, sell_price, ret = compute_signal_return(bars, t_date, hold_days=5)
        if ret is None:
            continue
        signals.append({
            'date': str(t_date),
            'code': code,
            'score': item['score'],
            'fm_score': item.get('fm_score', 0),
            'ml_score': item.get('ml_score', 0),
            'limit_up_bonus': item.get('limit_up_bonus', 0),
            'buy_price': round(buy_price, 2),
            'sell_price': round(sell_price, 2),
            'return': round(ret * 100, 2),
            'market_score': market_score,
            'pool_size': len(pool),
        })
    return signals


def run_backtest(all_day_bars, trading_dates, filter_mode):
    scorer = FusionScorer(MODEL_PATH)
    risk_guard = MarketRiskGuard()
    pool_builder = DynamicPoolBuilder(**POOL_CONFIG)
    
    all_signals = []
    for i, t_date in enumerate(trading_dates):
        sigs = backtest_single_day(all_day_bars, t_date, scorer, risk_guard, pool_builder, filter_mode)
        all_signals.extend(sigs)
        if (i + 1) % 30 == 0 or i == len(trading_dates) - 1:
            print(f"  [{filter_mode}] 进度 {i+1}/{len(trading_dates)} | 累计信号 {len(all_signals)}")
    
    return all_signals


def summarize(signals, label):
    if not signals:
        print(f"\n{'='*70}")
        print(f"策略: {label}")
        print("无信号")
        return
    
    rets = [s['return'] for s in signals]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    
    avg_ret = np.mean(rets)
    win_rate = len(wins) / len(rets) * 100 if rets else 0
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    max_win = max(rets) if rets else 0
    max_loss = min(rets) if rets else 0
    
    daily = defaultdict(list)
    for s in signals:
        daily[s['date']].append(s['return'])
    daily_rets = [np.mean(v) for v in daily.values()]
    daily_std = np.std(daily_rets) if len(daily_rets) > 1 else 0
    sharpe = (np.mean(daily_rets) / daily_std * np.sqrt(252)) if daily_std > 0 else 0
    
    # 累计收益
    cumulative_compound = 1.0
    for dr in daily_rets:
        cumulative_compound *= (1 + dr / 100)
    cumulative_compound = (cumulative_compound - 1) * 100
    cumulative_simple = sum(daily_rets)
    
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
    print(f"策略: {label}")
    print(f"{'='*70}")
    print(f"  总信号数:        {len(signals)}")
    print(f"  有信号交易日:    {len(daily_rets)}")
    print(f"  胜率:            {win_rate:.1f}% ({len(wins)}胜 / {len(losses)}负)")
    print(f"  单信号平均收益:  {avg_ret:+.2f}%")
    print(f"  平均盈利:        +{avg_win:.2f}%")
    print(f"  平均亏损:        {avg_loss:.2f}%")
    print(f"  盈亏比:          {win_loss_ratio:.2f}")
    print(f"  最大单笔盈利:    +{max_win:.2f}%")
    print(f"  最大单笔亏损:    {max_loss:.2f}%")
    print(f"  ──────────────────────────────────────")
    print(f"  日均收益:        {np.mean(daily_rets):+.2f}%")
    print(f"  日收益标准差:    {daily_std:.2f}%")
    print(f"  夏普比率(年化):  {sharpe:.2f}")
    print(f"  最大回撤:        {max_dd:.2f}%")
    print(f"  ──────────────────────────────────────")
    print(f"  累计收益(复利):  {cumulative_compound:+.2f}%")
    print(f"  累计收益(简单):  {cumulative_simple:+.2f}%")
    
    # 月度统计
    monthly_daily = defaultdict(lambda: defaultdict(list))
    for s in signals:
        month = s['date'][:7]
        monthly_daily[month][s['date']].append(s['return'])
    print(f"  月度统计:")
    for month in sorted(monthly_daily.keys()):
        days = monthly_daily[month]
        day_rets = [np.mean(v) for v in days.values()]
        month_signals = sum(len(v) for v in days.values())
        print(f"    {month}: {len(days)}个交易日, {month_signals}信号, 月收益={sum(day_rets):+.2f}%")


def main():
    print("=" * 70)
    print("新模型(ranker_clean_2025.pkl) 2025年全年回测")
    print("=" * 70)
    
    print("\n[1/3] 加载全市场数据...")
    all_day_bars = load_all_market_data()
    print(f"  加载完成: {len(all_day_bars)} 只股票")
    
    print("\n[2/3] 提取2025年交易日...")
    trading_dates = find_trading_dates(all_day_bars, year=2025)
    print(f"  共 {len(trading_dates)} 个交易日")
    if len(trading_dates) > 0:
        print(f"  范围: {trading_dates[0]} ~ {trading_dates[-1]}")
    
    print("\n[3/3] 开始回测...")
    results = {}
    for mode in ['none', 'a', 'b', 'ab']:
        print(f"\n>>> 回测模式: {mode}")
        signals = run_backtest(all_day_bars, trading_dates, mode)
        results[mode] = signals
        summarize(signals, f"{'原策略' if mode=='none' else '方案A' if mode=='a' else '方案B' if mode=='b' else '方案A+B'} ({mode})")
    
    output_path = Path("experiments/results/batch_backtest_baseline_2025.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVE] 详细结果已保存: {output_path}")


if __name__ == "__main__":
    main()
