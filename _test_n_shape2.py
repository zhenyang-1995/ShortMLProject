# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, 'src')
from data.tdx_parser import TDXParser
from features.n_shape_features import NShapeFeatureExtractor

parser = TDXParser()

for code, market in [('301248', 'sz'), ('603158', 'sh'), ('000762', 'sz'), ('003018', 'sz')]:
    try:
        day_bars = parser.read_day_bars(code, market)
        min5_bars = parser.read_min5_bars(code, market)
        
        extractor = NShapeFeatureExtractor()
        target_date = day_bars[-1].dt.date()
        nf = extractor.extract(code, day_bars, min5_bars, target_date)
        
        print(f"\n=== {code} ({market}) @ {target_date} ===")
        if nf:
            print(f"N字结构 detected!")
            print(f"  涨停日: {nf.limit_up_date}, 涨停收: {nf.limit_close:.2f}")
            print(f"  回调深度: {nf.pullback_depth:.2%}, 回调天数: {nf.pullback_days}")
            print(f"  T日收: {nf.t_close:.2f}, 反包幅度: {nf.rebound_ret:.2%}")
            print(f"  收盘/涨停高: {nf.rebound_close_vs_limit_high:.3f}")
        else:
            print("无N字结构")
            # 打印最近10天数据帮助调试
            print("最近10天日线:")
            for i in range(max(0, len(day_bars)-10), len(day_bars)):
                b = day_bars[i]
                prev = day_bars[i-1]
                ret = (b.close - prev.close) / prev.close
                print(f"  {b.dt.date()}: O={b.open:.2f} H={b.high:.2f} L={b.low:.2f} C={b.close:.2f} ret={ret:+.2%}")
    except Exception as e:
        print(f"{code} error: {e}")
