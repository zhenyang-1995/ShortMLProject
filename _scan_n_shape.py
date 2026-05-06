# -*- coding: utf-8 -*-
"""
扫描涨停板后回调N字反包形态的个股

N字反包模式定义：
1. 近期（最近15个交易日内）出现过涨停板（涨幅≥9.5%）
2. 涨停后次日未继续涨停（断板），随后出现回调（2-5个交易日）
3. 回调幅度适中（-3% ~ -15%），不跌破涨停阳线实体低点
4. 最近1-3天出现反弹阳线，收盘价收复回调失地或接近涨停日高点
5. 成交量在回调时缩量，反弹时放量（可选）
"""
import pickle, gzip, json, sys
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass

# 尝试加载已有的数据解析
sys.path.insert(0, 'src')
from data.tdx_parser import TDXParser

# 先读取最近的信号，缩小扫描范围
with open('signals/signal_2026-04-24.json', 'r', encoding='utf-8') as f:
    signal_data = json.load(f)

date_str = signal_data['date']
watchlist = set()
for s in signal_data.get('buy_signals', []):
    watchlist.add(s['code'])
for s in signal_data.get('watchlist', []):
    watchlist.add(s['code'])

print(f"信号日期: {date_str}, 关注池: {len(watchlist)} 只")

parser = TDXParser()


def is_limit_up(bar, prev_close):
    """判断是否涨停（考虑ST 5%和普通股10%/20%）"""
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    # 简化判断：涨幅>=9.5% 视为涨停
    return ret >= 0.095


def find_limit_up_bars(bars):
    """找出所有涨停K线的索引"""
    result = []
    for i in range(1, len(bars)):
        if is_limit_up(bars[i], bars[i-1].close):
            result.append(i)
    return result


def scan_n_shape(bars, code, name=""):
    """
    扫描N字反包形态
    返回匹配的形态列表
    """
    if len(bars) < 30:
        return []
    
    # 取最近30根K线
    recent = bars[-40:]
    limit_indices = find_limit_up_bars(recent)
    
    matches = []
    
    for li in limit_indices:
        # 涨停必须出现在最近15个交易日内（不包括今天）
        if li < 5 or li > 18:
            continue
            
        limit_bar = recent[li]
        limit_prev = recent[li-1]
        limit_high = limit_bar.high
        limit_low = limit_bar.low
        limit_open = limit_bar.open
        limit_close = limit_bar.close
        
        # 涨停次日未继续涨停（断板）
        if li + 1 >= len(recent):
            continue
        next_bar = recent[li + 1]
        next_ret = (next_bar.close - limit_close) / limit_close
        # 次日可以高开低走，也可以继续小涨，但不能继续涨停
        if is_limit_up(next_bar, limit_close):
            continue  # 连续涨停，排除
        
        # 找出回调低点：从涨停次日开始找最低点
        pullback_start = li + 1
        pullback_end = min(pullback_start + 6, len(recent) - 1)
        
        # 回调期间必须整体下跌，且最低收盘价低于涨停收盘价
        pullback_bars = recent[pullback_start:pullback_end+1]
        if len(pullback_bars) < 2:
            continue
            
        min_close = min(b.close for b in pullback_bars)
        max_close = max(b.close for b in pullback_bars)
        
        # 回调幅度
        pullback_pct = (min_close - limit_close) / limit_close
        
        # 回调不能跌破涨停阳线实体中点或开盘价（保留强势）
        # 放宽到不破涨停阳线低点
        if min_close < limit_low * 0.985:
            continue
        if pullback_pct < -0.18:
            continue  # 回调太深
        if pullback_pct > -0.01:
            continue  # 没怎么回调
        
        # 最近1-3根K线（反弹段）
        rebound_start = pullback_end - 2
        if rebound_start <= pullback_start:
            rebound_start = pullback_start + 1
        rebound_bars = recent[rebound_start:]
        if len(rebound_bars) < 1:
            continue
        
        last_bar = recent[-1]
        last2_bar = recent[-2] if len(recent) >= 2 else last_bar
        
        # 最近K线是阳线
        if last_bar.close <= last_bar.open:
            continue
        
        # 反弹收复条件（以下满足其一即可）
        score = 0
        reasons = []
        
        # 1. 最近收盘价接近或超过涨停日高点
        if last_bar.close >= limit_high * 0.98:
            score += 3
            reasons.append("收盘价接近涨停高点")
        
        # 2. 最近阳线实体反包了前一根阴线
        if last_bar.close > last2_bar.high and last2_bar.close < last2_bar.open:
            score += 2
            reasons.append("阳线反包前阴")
        
        # 3. 最近两天反弹幅度大
        rebound_ret = (last_bar.close - min_close) / min_close
        if rebound_ret > 0.03:
            score += 1
            reasons.append(f"反弹{rebound_ret:.1%}")
        
        # 4. 收盘价高于涨停日收盘价（完全反包）
        if last_bar.close >= limit_close:
            score += 2
            reasons.append("收复涨停收盘价")
        
        if score < 3:
            continue
        
        # 计算额外信息
        total_ret = (last_bar.close - limit_prev.close) / limit_prev.close
        
        matches.append({
            'code': code,
            'name': name,
            'score': score,
            'limit_date': limit_bar.dt.strftime('%Y-%m-%d'),
            'limit_close': limit_close,
            'pullback_low': min_close,
            'pullback_pct': pullback_pct,
            'last_date': last_bar.dt.strftime('%Y-%m-%d'),
            'last_close': last_bar.close,
            'last_open': last_bar.open,
            'rebound_ret': rebound_ret,
            'total_ret_from_limit_prev': total_ret,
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


# 先从信号池的股票开始扫描
results = []
stock_names = {}
try:
    with open('data/stock_names.json', 'r', encoding='utf-8') as f:
        stock_names = json.load(f)
except:
    pass

print("\n扫描信号池中的股票...")
for code in sorted(watchlist):
    market = determine_market(code)
    try:
        bars = parser.read_day_bars(code, market)
        if len(bars) < 30:
            continue
        name = stock_names.get(code, "")
        matches = scan_n_shape(bars, code, name)
        results.extend(matches)
    except Exception as e:
        pass

# 按score排序
results.sort(key=lambda x: (-x['score'], x['pullback_pct']))

print(f"\n找到 {len(results)} 只N字反包形态个股：")
print("=" * 120)
print(f"{'代码':<10} {'名称':<8} {'score':<6} {'涨停日':<12} {'涨停收':<8} {'回调低':<8} {'回调幅度':<10} {'最新日':<12} {'最新收':<8} {'反弹':<8} {'信号':<30}")
print("=" * 120)

for r in results[:30]:
    print(f"{r['code']:<10} {r['name']:<8} {r['score']:<6} {r['limit_date']:<12} {r['limit_close']:<8.2f} {r['pullback_low']:<8.2f} {r['pullback_pct']:<10.2%} {r['last_date']:<12} {r['last_close']:<8.2f} {r['rebound_ret']:<8.2%} {r['reasons']:<30}")

# 再扫描全市场（最近3个月成交量活跃的股票）
print("\n\n正在扫描全市场高活跃股票（需要几分钟）...")
all_results = []
count = 0
for market in ['sh', 'sz']:
    for code, mkt, filepath in parser.iter_all_stocks(market, 'day'):
        count += 1
        if count % 1000 == 0:
            print(f"  已扫描 {count} 只...")
        try:
            bars = parser.read_day_bars(code, market)
            if len(bars) < 60:
                continue
            # 活跃度筛选：最近20日平均成交额>5000万
            recent_amount = [b.amount for b in bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 50_000_000:
                continue
            name = stock_names.get(code, "")
            matches = scan_n_shape(bars, code, name)
            all_results.extend(matches)
        except Exception as e:
            pass

all_results.sort(key=lambda x: (-x['score'], x['pullback_pct']))

print(f"\n全市场扫描完成，共扫描 {count} 只股票，找到 {len(all_results)} 只N字反包形态：")
print("=" * 130)
print(f"{'代码':<10} {'名称':<8} {'score':<6} {'涨停日':<12} {'涨停收':<8} {'回调低':<8} {'回调幅度':<10} {'最新日':<12} {'最新收':<8} {'反弹':<8} {'信号':<30}")
print("=" * 130)

for r in all_results[:50]:
    print(f"{r['code']:<10} {r['name']:<8} {r['score']:<6} {r['limit_date']:<12} {r['limit_close']:<8.2f} {r['pullback_low']:<8.2f} {r['pullback_pct']:<10.2%} {r['last_date']:<12} {r['last_close']:<8.2f} {r['rebound_ret']:<8.2%} {r['reasons']:<30}")
