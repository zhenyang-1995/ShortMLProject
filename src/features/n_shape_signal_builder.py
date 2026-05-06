# -*- coding: utf-8 -*-
"""
N字反包尾盘信号生成器（v2 全市场模型）

在T日收盘后，扫描全市场主板个股，识别处于N字反包结构关键节点的股票，
使用训练好的LightGBM模型打分，并输出推荐买入价区间。

过滤规则：
- 只保留上海主板（600/601/603/605）和深圳主板（000/001/002/003）
- 排除ST股（涨停幅度在4.5%~5.5%之间的不视为涨停）
- 不扫描科创板（688）、创业板（300）、北交所（8/4开头）
"""
import sys
import pickle
import gzip
from datetime import date
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')

from data.tdx_parser import TDXParser, Bar
from features.n_shape_features import NShapeFeatureExtractor, NShapeFeatures


class NShapeSignalBuilder:
    """N字反包尾盘选股信号生成器"""
    
    def __init__(self, model_path: str = 'data/training/n_shape_ranker.pkl'):
        self.extractor = NShapeFeatureExtractor()
        self.model = None
        self.feature_names = NShapeFeatures.feature_names()
        
        if Path(model_path).exists():
            with open(model_path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.feature_names = data.get('feature_names', self.feature_names)
        else:
            print(f"警告: 模型文件不存在 {model_path}，将仅输出规则筛选结果")
    
    def is_main_board(self, code: str) -> bool:
        """判断是否为主板股票"""
        if code.startswith(('sh_', 'sz_')):
            code = code[3:]
        if code.startswith(('600', '601', '603', '605')):
            return True
        if code.startswith(('000', '001', '002', '003')):
            return True
        return False
    
    def scan_market(self, target_date: Optional[date] = None,
                    max_stocks: int = 5000,
                    min_amount: float = 30_000_000,
                    score_threshold: float = 0.0) -> List[Dict]:
        """
        扫描全市场主板个股，返回N字反包信号列表
        """
        cache_dir = Path('data/cache')
        
        # 过滤出主板个股缓存
        day_files = [p for p in cache_dir.glob('*_day.pkl.gz') if self.is_main_board(p.stem)]
        
        results = []
        count = 0
        
        for df in sorted(day_files, key=lambda p: p.stat().st_size, reverse=True):
            if count >= max_stocks:
                break
            count += 1
            
            code = df.stem.replace('_day', '').replace('sh_', '').replace('sz_', '')
            
            try:
                day_bars = self._load_bars(df)
                if len(day_bars) < 60:
                    continue
                
                # 活跃度过滤
                recent_amount = [b.amount for b in day_bars[-20:]]
                avg_amount = sum(recent_amount) / len(recent_amount)
                if avg_amount < min_amount:
                    continue
                
                # 确定target_date
                if target_date is None:
                    t_idx = len(day_bars) - 1
                    target_date_actual = day_bars[t_idx].dt.date() if hasattr(day_bars[t_idx].dt, 'date') else day_bars[t_idx].dt
                else:
                    t_idx = None
                    for i, b in enumerate(day_bars):
                        d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                        if d == target_date:
                            t_idx = i
                            break
                    if t_idx is None:
                        continue
                    target_date_actual = target_date
                
                # 加载5分钟数据
                min5_file = df.parent / df.name.replace('_day', '_min5')
                min5_bars = []
                if min5_file.exists():
                    try:
                        min5_bars = self._load_bars(min5_file)
                    except Exception:
                        pass
                
                # 提取N字特征
                nf = self.extractor.extract(code, day_bars, min5_bars if min5_bars else None,
                                           target_date_actual, None)
                if nf is None:
                    continue
                
                # 模型打分
                features_vec = nf.to_vector()
                score = 0.5
                if self.model is not None:
                    X = features_vec.reshape(1, -1)
                    score = float(self.model.predict(X)[0])
                
                if score < score_threshold:
                    continue
                
                # 计算买入价区间（基于历史成功样本统计）
                # 全市场模型统计：成功样本T+1开盘相对T收盘的25-75分位为[-1.20%, +0.45%]
                buy_zone_low = nf.t_close * 0.988
                buy_zone_high = nf.t_close * 1.005
                
                results.append({
                    'code': code,
                    'date': str(target_date_actual),
                    'score': round(score, 4),
                    'limit_date': str(nf.limit_up_date) if nf.limit_up_date else None,
                    'limit_close': nf.limit_close,
                    'limit_high': nf.limit_high,
                    'pullback_low': nf.pullback_low,
                    'pullback_depth': round(nf.pullback_depth, 4),
                    'pullback_days': nf.pullback_days,
                    't_close': nf.t_close,
                    't_open': nf.t_open,
                    'rebound_ret': round(nf.rebound_ret, 4),
                    'rebound_body_pct': round(nf.rebound_body_pct, 4),
                    'buy_zone_low': round(buy_zone_low, 2),
                    'buy_zone_high': round(buy_zone_high, 2),
                    'alignment_score': nf.alignment_score,
                    'trend_15m': nf.trend_15m_bull,
                    'trend_30m': nf.trend_30m_bull,
                    'trend_60m': nf.trend_60m_bull,
                    'vol_ratio': round(nf.rebound_vol_vs_limit, 2),
                    'price_vs_ma20': round(nf.price_vs_ma20, 3),
                    'boll_position': round(nf.boll_position, 2),
                })
                
            except Exception as e:
                continue
        
        # 按分数排序
        results.sort(key=lambda x: x['score'], reverse=True)
        return results
    
    @staticmethod
    def _load_bars(path: Path):
        with gzip.open(path, 'rb') as f:
            return pickle.load(f)


def main():
    """示例：扫描最近交易日"""
    builder = NShapeSignalBuilder()
    signals = builder.scan_market(max_stocks=2000, score_threshold=0.0)
    
    print(f"找到 {len(signals)} 只N字反包候选股\n")
    print(f"{'代码':<10} {'分数':<8} {'涨停日':<12} {'涨停收':<8} {'回调低':<8} {'回调深度':<10} {'T日收':<8} {'反包幅度':<8} {'共振':<6} {'买入区间':<20} {'MA20位置':<10}")
    print("=" * 130)
    
    for s in signals[:30]:
        print(f"{s['code']:<10} {s['score']:<8.4f} {str(s['limit_date']):<12} {s['limit_close']:<8.2f} "
              f"{s['pullback_low']:<8.2f} {s['pullback_depth']:<10.2%} {s['t_close']:<8.2f} "
              f"{s['rebound_ret']:<8.2%} {s['alignment_score']:<6} "
              f"[{s['buy_zone_low']:.2f}, {s['buy_zone_high']:.2f}] {s['price_vs_ma20']:<10.3f}")


if __name__ == '__main__':
    main()
