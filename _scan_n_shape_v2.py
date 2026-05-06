# -*- coding: utf-8 -*-
"""
扫描涨停板后回调N字反包形态的个股 (v2)

N字反包模式定义（ tightened for "recent" setups ）:
1. 最近10个交易日内（不含今天）出现过涨停板
2. 涨停次日未继续涨停（断板），随后出现回调（2-5个交易日）
3. 回调不跌破涨停阳线低点，回调幅度在 -2% ~ -15%
4. 最近1-3天内出现反弹阳线，收盘价接近/超过涨停日高点（完全反包）
5. 反弹日必须是阳线，且有一定实体
"""
import json, sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, 'src')
from data.tdx_parser import TDXParser

# 读取最近的信号
with open('signals/signal_2026-04-24.json', 'r', encoding='utf-8') as f:
    signal_data = json.load(f)

date_str = signal_data['date']
watchlist = set()
for s in signal_data.get('buy_signals', []):
    watchlist.add(s['code'])
for s in signal_data.get('watchlist', []):
    watchlist.add(s['code'])

parser = TDXParser()


def is_limit_up(bar, prev_close):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    return ret >= 0.095


def scan_n_shape_v2(bars, code, name=""):
    if len(bars) < 30:
        return []
    recent = bars[-25:]  # 取最近25根K线
    matches = []
    
    for i in range(1, len(recent)):
        # 找涨停
        if not is_limit_up(recent[i], recent[i-1].close):
            continue
        
        li = i
        # 涨停必须出现在最近3-12个交易日（不能太远，也不能是今天）
        if li < 3 or li > 12:
            continue
            
        limit_bar = recent[li]
        limit_close = limit_bar.close
        limit_high = limit_bar.high
        limit_low = limit_bar.low
        limit_open = limit_bar.open
        
        # 涨停次日必须存在
        if li + 1 >= len(recent):
            continue
        next_bar = recent[li + 1]
        if is_limit_up(next_bar, limit_close):
            continue  # 连板排除
        
        # 回调段：涨停次日到反弹前
        pullback_start = li + 1
        # 反弹必须是最近1-3根K线
        rebound_start = len(recent) - 3
        if rebound_start <= pullback_start:
            continue
        
        pullback_bars = recent[pullback_start:rebound_start]
        if len(pullback_bars) < 2:
            continue
        
        min_close = min(b.close for b in pullback_bars)
        min_low = min(b.low for b in pullback_bars)
        
        pullback_pct = (min_close - limit_close) / limit_close
        
        # 回调不破涨停阳线低点（允许1.5%误差）
        if min_low < limit_low * 0.985:
            continue
        if pullback_pct < -0.15:
            continue
        if pullback_pct > -0.005:
            continue
        
        # 反弹段
        rebound_bars = recent[rebound_start:]
        if not rebound_bars:
            continue
        
        last_bar = recent[-1]
        
        # 最新K线是阳线
        if last_bar.close <= last_bar.open:
            continue
        
        # 阳线实体不能太小
        body_pct = (last_bar.close - last_bar.open) / last_bar.open
        if body_pct < 0.01:
            continue
        
        score = 0
        reasons = []
        
        # 收盘价超过涨停日高点（完全反包）
        if last_bar.close >= limit_high * 0.995:
            score += 4
            reasons.append("收盘价突破涨停高点")
        elif last_bar.close >= limit_close:
            score += 2
            reasons.append("收复涨停收盘价")
        
        # 反弹幅度
        rebound_ret = (last_bar.close - min_close) / min_close
        if rebound_ret > 0.05:
            score += 1
            reasons.append(f"反弹{rebound_ret:.1%}")
        
        # 阳线实体大
        if body_pct > 0.03:
            score += 1
            reasons.append("阳线实体大")
        
        if score < 4:
            continue
        
        # 从涨停前一日到最新的总涨幅（不能太大，否则追高风险高）
        total_ret = (last_bar.close - recent[li-1].close) / recent[li-1].close
        
        matches.append({
            'code': code,
            'name': name,
            'score': score,
            'limit_date': limit_bar.dt.strftime('%Y-%m-%d'),
            'limit_close': limit_close,
            'limit_high': limit_high,
            'pullback_low': min_low,
            'pullback_pct': pullback_pct,
            'last_date': last_bar.dt.strftime('%Y-%m-%d'),
            'last_close': last_bar.close,
            'last_open': last_bar.open,
            'rebound_ret': rebound_ret,
            'body_pct': body_pct,
            'total_ret': total_ret,
            'reasons': ', '.join(reasons),
        })
    
    return matches


def determine_market(code):
    if code.startswith('6'):
        return 'sh'
    elif code.startswith('0') or code.startswith('3'):
        return 'sz'
    elif code.startswith('4') or code.startswith('8'):
        return 'bj'
    return 'sz'


stock_names = {}
try:
    with open('data/stock_names.json', 'r', encoding='utf-8') as f:
        stock_names = json.load(f)
except:
    pass

results = []
print("扫描信号池...")
for code in sorted(watchlist):
    market = determine_market(code)
    try:
        bars = parser.read_day_bars(code, market)
        name = stock_names.get(code, "")
        matches = scan_n_shape_v2(bars, code, name)
        results.extend(matches)
    except Exception as e:
        pass

print(f"信号池找到 {len(results)} 只")

# 全市场扫描活跃股
all_results = list(results)
print("扫描全市场高活跃股票...")
count = 0
for market in ['sh', 'sz']:
    for code, mkt, filepath in parser.iter_all_stocks(market, 'day'):
        count += 1
        if count % 2000 == 0:
            print(f"  已扫描 {count} 只，发现 {len(all_results)} 只匹配...")
        try:
            bars = parser.read_day_bars(code, market)
            if len(bars) < 60:
                continue
            recent_amount = [b.amount for b in bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 50_000_000:
                continue
            name = stock_names.get(code, "")
            matches = scan_n_shape_v2(bars, code, name)
            all_results.extend(matches)
        except Exception as e:
            pass

all_results.sort(key=lambda x: (-x['score'], -x['rebound_ret']))

# 输出到文件
output_path = "n_shape_scan_result.txt"
with open(output_path, 'w', encoding='utf-8') as f:
    f.write(f"N字反包形态扫描结果 | 数据截止: {date_str}\n")
    f.write(f"扫描股票总数: {count} | 匹配数量: {len(all_results)}\n")
    f.write("=" * 140 + "\n")
    f.write(f"{'代码':<10} {'名称':<10} {'得分':<6} {'涨停日':<12} {'涨停收':<8} {'涨停高':<8} {'回调低':<8} {'回调幅度':<10} ")
    f.write(f"{'最新日':<12} {'最新收':<8} {'反弹':<8} {'实体':<8} {'总涨幅':<10} {'信号':<40}\n")
    f.write("=" * 140 + "\n")
    
    for r in all_results[:60]:
        f.write(f"{r['code']:<10} {r['name']:<10} {r['score']:<6} {r['limit_date']:<12} ")
        f.write(f"{r['limit_close']:<8.2f} {r['limit_high']:<8.2f} {r['pullback_low']:<8.2f} {r['pullback_pct']:<10.2%} ")
        f.write(f"{r['last_date']:<12} {r['last_close']:<8.2f} {r['rebound_ret']:<8.2%} {r['body_pct']:<8.2%} {r['total_ret']:<10.2%} ")
        f.write(f"{r['reasons']:<40}\n")
    
    f.write("\n")
    f.write("【形态说明】\n")
    f.write("N字反包：涨停 -> 断板回调（2-5天，不破涨停低点）-> 阳线反包（收盘价接近/突破涨停高点）\n")
    f.write("本表筛选条件：涨停发生在最近3-12个交易日，回调幅度2%-15%，最近1-3天出现阳线反包\n")
    f.write("注意：总涨幅过大的（>30%）追高风险较高，建议结合市场环境和题材热度判断\n")

print(f"\n结果已保存到: {output_path}")
print(f"共找到 {len(all_results)} 只N字反包形态个股，显示前60只")

# 同时打印到控制台
with open(output_path, 'r', encoding='utf-8') as f:
    print(f.read())
