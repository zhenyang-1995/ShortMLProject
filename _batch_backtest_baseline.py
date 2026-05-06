"""
Baseline FM+ML 全市场2026年回测脚本
对比三种策略：
  none = 原策略（涨停加分）
  a    = 方案A（过滤连板≥2 + 过滤高位近新高且5日涨幅>20%）
  b    = 方案B（弱势市场market_score<50取消涨停加分）
  ab   = 方案A+方案B

回测规则：
  - T日收盘后选股，T+1日开盘价买入
  - 持有5个交易日，T+5日收盘价卖出
  - 若T+5日无数据（停牌），则跳过该信号
  - 每日最多买入 max_positions 只（由市场风控决定）
"""

import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')

import json
import numpy as np
from datetime import date
from pathlib import Path

from experiments.daily_selector import (
    load_all_market_data,
    FusionScorer, MarketRiskGuard, DynamicPoolBuilder,
    POOL_CONFIG, MODEL_PATH, MIN_CANDIDATES, MIN_SCORE_THRESHOLD,
)


def find_trading_dates(all_day_bars, year=2026):
    """从全市场数据中找出该年所有交易日"""
    dates = set()
    for bars in all_day_bars.values():
        for b in bars:
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d.year == year:
                dates.add(d)
    return sorted(dates)


def compute_signal_return(bars, t_date, hold_days=5):
    """
    计算单只股票的持有期收益。
    买入价 = T+1 开盘价，卖出价 = T+hold_days 收盘价。
    若对应日无数据则返回 None。
    """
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
    """回测单个交易日，返回该日所有信号的收益列表"""
    # 1. 市场风控
    risk = risk_guard.analyze(all_day_bars, t_date)
    market_score = risk['market_score']
    max_positions = risk['max_positions']

    # 2. 候选池
    pool = pool_builder.build_pool(all_day_bars, t_date)
    if len(pool) < MIN_CANDIDATES:
        return []

    # 3. 打分
    ranked = scorer.score_pool(all_day_bars, t_date, pool, market_score, filter_mode=filter_mode)
    if not ranked:
        return []

    # 4. 生成买入信号（取前 max_positions 个，需满足最低分数阈值）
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
            'return': round(ret * 100, 2),  # 百分比
            'market_score': market_score,
            'pool_size': len(pool),
        })
    return signals


def run_backtest(all_day_bars, trading_dates, filter_mode):
    """批量回测一种策略"""
    scorer = FusionScorer(MODEL_PATH)
    risk_guard = MarketRiskGuard()
    pool_builder = DynamicPoolBuilder(**POOL_CONFIG)

    all_signals = []
    for i, t_date in enumerate(trading_dates):
        sigs = backtest_single_day(all_day_bars, t_date, scorer, risk_guard, pool_builder, filter_mode)
        all_signals.extend(sigs)
        if (i + 1) % 10 == 0 or i == len(trading_dates) - 1:
            print(f"  [{filter_mode}] 进度 {i+1}/{len(trading_dates)} | 累计信号 {len(all_signals)}")

    return all_signals


def summarize(signals, label):
    """汇总统计"""
    if not signals:
        print(f"\n{'='*60}")
        print(f"策略: {label}")
        print("无信号")
        return

    returns = [s['return'] for s in signals]
    wins = [r for r in returns if r > 0]
    losses = [r for r in returns if r <= 0]

    avg_ret = np.mean(returns)
    win_rate = len(wins) / len(returns) * 100 if returns else 0
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    max_win = max(returns) if returns else 0
    max_loss = min(returns) if returns else 0
    total_ret = sum(returns)

    print(f"\n{'='*60}")
    print(f"策略: {label}")
    print(f"{'='*60}")
    print(f"  总信号数:      {len(signals)}")
    print(f"  胜率:          {win_rate:.1f}% ({len(wins)}胜 / {len(losses)}负)")
    print(f"  平均收益:      {avg_ret:+.2f}%")
    print(f"  平均盈利:      +{avg_win:.2f}%")
    print(f"  平均亏损:      {avg_loss:.2f}%")
    print(f"  最大盈利:      +{max_win:.2f}%")
    print(f"  最大亏损:      {max_loss:.2f}%")
    print(f"  累计收益(简单加总): {total_ret:+.2f}%")

    # 按日统计
    from collections import defaultdict
    daily = defaultdict(list)
    for s in signals:
        daily[s['date']].append(s['return'])

    daily_rets = [np.mean(v) for v in daily.values()]
    if daily_rets:
        print(f"  交易日数:      {len(daily_rets)}")
        print(f"  日均收益:      {np.mean(daily_rets):+.2f}%")
        print(f"  日收益标准差:  {np.std(daily_rets):.2f}%")
        print(f"  夏普(近似):    {np.mean(daily_rets)/np.std(daily_rets)*np.sqrt(252):.2f}" if np.std(daily_rets) > 0 else "  夏普(近似):    N/A")


def main():
    print("=" * 70)
    print("Baseline FM+ML 全市场2026年回测")
    print("=" * 70)

    print("\n[1/3] 加载全市场数据...")
    all_day_bars = load_all_market_data()
    print(f"  加载完成: {len(all_day_bars)} 只股票")

    print("\n[2/3] 提取2026年交易日...")
    trading_dates = find_trading_dates(all_day_bars, year=2026)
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

    # 保存详细结果
    output_path = Path("experiments/results/batch_backtest_baseline_2026.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVE] 详细结果已保存: {output_path}")


if __name__ == "__main__":
    main()
