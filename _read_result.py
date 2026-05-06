import sys
sys.path.insert(0, r"D:\ShortMLProject\src")
import gzip, pickle, numpy as np

with gzip.open(r'D:\ShortMLProject\experiments\results\exp_2026_q1_detail.pkl.gz', 'rb') as f:
    data = pickle.load(f)

result = data['result']
trades = result.trades
buys = [t for t in trades if t.action == 'BUY']
sells = [t for t in trades if t.action == 'SELL']

print("=" * 60)
print("2026年Q1回测汇总 (10万本金)")
print("=" * 60)
print(f"初始本金:     {result.initial_capital:,.2f}")
print(f"最终资产:     {result.final_assets:,.2f}")
print(f"总收益:       {(result.final_assets/result.initial_capital-1)*100:+.2f}%")
print(f"绝对盈亏:     {result.final_assets - result.initial_capital:+.2f}")
print(f"买入次数:     {len(buys)}")
print(f"卖出次数:     {len(sells)}")

# Max drawdown
max_dd = 0.0
peak = result.initial_capital
for rec in result.daily_records:
    if rec.total_assets > peak:
        peak = rec.total_assets
    dd = (peak - rec.total_assets) / peak * 100
    if dd > max_dd:
        max_dd = dd
print(f"最大回撤:     {max_dd:.2f}%")

# Sharpe
dr = [(result.daily_records[i].total_assets / result.daily_records[i-1].total_assets) - 1
      for i in range(1, len(result.daily_records))]
sharpe = np.mean(dr) / np.std(dr) * np.sqrt(252) if dr and np.std(dr) > 0 else 0
print(f"夏普比率:     {sharpe:.2f}")

# Win rate
buy_map = {}
for b in buys:
    buy_map[(b.code, b.date)] = b

sell_pnl = []
for t in sells:
    if t.reason == 'FINAL_CLEAR':
        continue
    for b in buys:
        if b.code == t.code and b.date < t.date:
            pnl = (t.price - b.price) / b.price * 100
            sell_pnl.append(pnl)
            break

if sell_pnl:
    wins = [p for p in sell_pnl if p > 0]
    losses = [p for p in sell_pnl if p <= 0]
    print(f"胜率:         {len(wins)/len(sell_pnl)*100:.1f}%")
    print(f"平均盈利:     {np.mean(wins):.2f}%" if wins else "平均盈利: N/A")
    print(f"平均亏损:     {np.mean(losses):.2f}%" if losses else "平均亏损: N/A")
    if wins and losses:
        print(f"盈亏比:       {abs(np.mean(wins)/np.mean(losses)):.2f}")

# 资产曲线关键点
print(f"\n资产曲线关键点:")
print(f"  最高资产:   {max(rec.total_assets for rec in result.daily_records):,.2f}")
print(f"  最低资产:   {min(rec.total_assets for rec in result.daily_records):,.2f}")
print(f"  交易日数:   {len(result.daily_records)}")

print("=" * 60)
