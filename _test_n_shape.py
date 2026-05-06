# -*- coding: utf-8 -*-
"""快速测试N字特征提取"""
import sys
sys.path.insert(0, 'src')
from data.tdx_parser import TDXParser
from features.n_shape_features import NShapeFeatureExtractor

parser = TDXParser()
code = '003018'
market = 'sz'

day_bars = parser.read_day_bars(code, market)
min5_bars = parser.read_min5_bars(code, market)

print(f"{code} 日线: {len(day_bars)} 根, 5分钟: {len(min5_bars)} 根")

extractor = NShapeFeatureExtractor()

# 测试最近几个交易日
for i in range(max(0, len(day_bars)-10), len(day_bars)):
    target_date = day_bars[i].dt.date()
    nf = extractor.extract(code, day_bars, min5_bars, target_date)
    if nf:
        print(f"\n{target_date}: N字结构 detected!")
        print(f"  涨停日: {nf.limit_up_date}, 涨停收: {nf.limit_close:.2f}, 涨停高: {nf.limit_high:.2f}")
        print(f"  回调低: {nf.pullback_low:.2f}, 回调深度: {nf.pullback_depth:.2%}")
        print(f"  T日收: {nf.t_close:.2f}, 反包幅度: {nf.rebound_ret:.2%}")
        print(f"  多周期共振: {nf.alignment_score}, 15m/30m/60m: {nf.trend_15m_bull}/{nf.trend_30m_bull}/{nf.trend_60m_bull}")
    else:
        print(f"{target_date}: 无N字结构")
