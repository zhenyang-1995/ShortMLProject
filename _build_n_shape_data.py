# -*- coding: utf-8 -*-
"""
构建N字反包模型训练数据

流程：
1. 遍历全市场股票
2. 对每个交易日，检测是否处于N字反包节点
3. 如果是，提取NShapeFeatures
4. 计算T+1开盘买入后的持有收益作为标签
5. 保存训练样本

使用环境: shortml conda
"""
import sys, os, pickle, gzip, json
from datetime import date, timedelta
from dataclasses import dataclass
from typing import List, Optional, Dict
from pathlib import Path
import numpy as np

sys.path.insert(0, 'src')
from data.tdx_parser import TDXParser, Bar
from features.n_shape_features import NShapeFeatureExtractor, NShapeFeatures
from features.feature_engine import calc_market_features

# 为了节省内存，不使用LabelBuilder的复杂退出逻辑，直接用固定持有期收益率
COMMISSION = 0.0003
SLIPPAGE = 0.001
STAMP_TAX = 0.001
TOTAL_COST = COMMISSION * 2 + STAMP_TAX + SLIPPAGE * 2  # ~0.006


@dataclass
class NShapeSample:
    code: str
    date: date
    features: np.ndarray          # NShapeFeatures向量
    feature_names: List[str]
    label_binary: int             # 1=成功，0=失败
    label_rank: int               # 按收益五分位
    actual_return: float          # T+1开盘买入，持有N天后的净收益
    t1_open: float                # T+1开盘价
    t_close: float                # T日收盘价
    limit_close: float            # 涨停收盘价
    limit_high: float             # 涨停高点
    pullback_low: float           # 回调低点
    hold_days: int                # 持有天数
    max_profit_pct: float         # 持有期内最大浮盈
    max_loss_pct: float           # 持有期内最大浮亏
    raw_features: Optional[NShapeFeatures] = None


def compute_label(day_bars: List[Bar], t_idx: int, hold_days: int = 3) -> Optional[dict]:
    """
    T+1开盘买入，持有hold_days天后收盘卖出
    返回收益和相关统计
    """
    if t_idx + 1 + hold_days >= len(day_bars):
        return None
    
    t1_bar = day_bars[t_idx + 1]
    exit_bar = day_bars[t_idx + 1 + hold_days]
    
    entry_price = t1_bar.open * (1 + SLIPPAGE)
    exit_price = exit_bar.close * (1 - SLIPPAGE)
    
    gross_return = (exit_price - entry_price) / entry_price
    actual_return = gross_return - TOTAL_COST
    
    # 持有期内最大浮盈/浮亏
    max_profit = 0.0
    max_loss = 0.0
    for i in range(t_idx + 1, min(t_idx + 1 + hold_days + 1, len(day_bars))):
        profit = (day_bars[i].high - entry_price) / entry_price
        loss = (day_bars[i].low - entry_price) / entry_price
        max_profit = max(max_profit, profit)
        max_loss = min(max_loss, loss)
    
    return {
        'actual_return': actual_return,
        'gross_return': gross_return,
        't1_open': t1_bar.open,
        'entry_price': entry_price,
        'exit_price': exit_price,
        'max_profit': max_profit,
        'max_loss': max_loss,
    }


def build_n_shape_samples_for_stock(code: str, day_bars: List[Bar],
                                    min5_bars: List[Bar],
                                    market_stats_cache: Dict[date, Dict],
                                    hold_days: int = 3,
                                    profit_threshold: float = 0.03) -> List[NShapeSample]:
    """
    为单只股票构建N字反包样本
    """
    if len(day_bars) < 60:
        return []
    
    extractor = NShapeFeatureExtractor()
    samples = []
    
    # 从第30根开始到倒数(hold_days+2)根
    for t_idx in range(30, len(day_bars) - hold_days - 1):
        target_date = day_bars[t_idx].dt.date() if hasattr(day_bars[t_idx].dt, 'date') else day_bars[t_idx].dt
        
        # 获取市场环境
        market_stats = market_stats_cache.get(target_date)
        
        # 提取N字特征
        nf = extractor.extract(code, day_bars, min5_bars, target_date, market_stats)
        if nf is None:
            continue
        
        # 计算标签
        label_info = compute_label(day_bars, t_idx, hold_days)
        if label_info is None:
            continue
        
        actual_return = label_info['actual_return']
        label_binary = 1 if actual_return >= profit_threshold else 0
        
        sample = NShapeSample(
            code=code,
            date=target_date,
            features=nf.to_vector(),
            feature_names=NShapeFeatures.feature_names(),
            label_binary=label_binary,
            label_rank=0,  # 稍后统一分配
            actual_return=actual_return,
            t1_open=label_info['t1_open'],
            t_close=nf.t_close,
            limit_close=nf.limit_close,
            limit_high=nf.limit_high,
            pullback_low=nf.pullback_low,
            hold_days=hold_days,
            max_profit_pct=label_info['max_profit'],
            max_loss_pct=label_info['max_loss'],
            raw_features=nf,
        )
        samples.append(sample)
    
    return samples


def determine_market(code: str) -> str:
    if code.startswith('6'):
        return 'sh'
    elif code.startswith('0') or code.startswith('3'):
        return 'sz'
    return 'sz'


def main():
    parser = TDXParser()
    
    # 参数
    HOLD_DAYS = 3           # 持有3天
    PROFIT_THRESHOLD = 0.03  # 3%收益算成功
    MIN_AMOUNT = 50_000_000  # 近20日平均成交额5千万
    
    print(f"开始构建N字反包训练数据...")
    print(f"持有期: {HOLD_DAYS}天, 成功阈值: {PROFIT_THRESHOLD:.1%}")
    
    # 第一步：加载所有日线数据到内存（为了计算市场特征）
    print("\n第一步：加载日线数据...")
    all_day_bars = {}
    stock_names = {}
    try:
        with open('data/stock_names.json', 'r', encoding='utf-8') as f:
            stock_names = json.load(f)
    except:
        pass
    
    count = 0
    for market in ['sh', 'sz']:
        for code, mkt, filepath in parser.iter_all_stocks(market, 'day'):
            count += 1
            if count % 2000 == 0:
                print(f"  已加载 {count} 只股票...")
            try:
                bars = parser.read_day_bars(code, market)
                if len(bars) < 60:
                    continue
                # 活跃度过滤：最近20日平均成交额
                recent_amount = [b.amount for b in bars[-20:]]
                avg_amount = sum(recent_amount) / len(recent_amount)
                if avg_amount < MIN_AMOUNT:
                    continue
                all_day_bars[code] = bars
            except Exception as e:
                pass
    
    print(f"共加载 {len(all_day_bars)} 只活跃股票")
    
    # 第二步：预计算每日市场环境特征
    print("\n第二步：预计算市场环境特征...")
    all_dates = set()
    for bars in all_day_bars.values():
        for b in bars:
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            all_dates.add(d)
    
    all_dates = sorted(all_dates)
    market_stats_cache = {}
    
    for i, d in enumerate(all_dates):
        if i % 100 == 0:
            print(f"  已计算 {i}/{len(all_dates)} 天...")
        try:
            stats = calc_market_features(all_day_bars, d)
            market_stats_cache[d] = stats
        except Exception as e:
            market_stats_cache[d] = {}
    
    print(f"市场环境特征计算完成，共 {len(market_stats_cache)} 天")
    
    # 第三步：遍历每只股票，提取N字样本
    print("\n第三步：提取N字反包样本...")
    all_samples = []
    
    for idx, (code, day_bars) in enumerate(all_day_bars.items()):
        if idx % 500 == 0:
            print(f"  已处理 {idx}/{len(all_day_bars)} 只股票，找到 {len(all_samples)} 个样本...")
        
        market = determine_market(code)
        
        # 加载5分钟数据
        min5_bars = []
        try:
            min5_bars = parser.read_min5_bars(code, market)
        except Exception as e:
            pass
        
        samples = build_n_shape_samples_for_stock(
            code, day_bars, min5_bars, market_stats_cache,
            hold_days=HOLD_DAYS, profit_threshold=PROFIT_THRESHOLD
        )
        all_samples.extend(samples)
    
    print(f"\n共提取 {len(all_samples)} 个N字反包样本")
    
    if len(all_samples) < 100:
        print("样本太少，无法训练模型")
        return
    
    # 第四步：按日期分组，分配rank标签（五分位）
    print("\n第四步：分配Rank标签...")
    samples_by_date = {}
    for s in all_samples:
        samples_by_date.setdefault(s.date, []).append(s)
    
    for d, samples in samples_by_date.items():
        samples.sort(key=lambda x: x.actual_return, reverse=True)
        n = len(samples)
        for i, s in enumerate(samples):
            s.label_rank = min(4, int(i / (n / 5)))
    
    # 统计
    pos = sum(1 for s in all_samples if s.label_binary == 1)
    neg = len(all_samples) - pos
    print(f"正样本: {pos} ({pos/len(all_samples):.1%}), 负样本: {neg} ({neg/len(all_samples):.1%})")
    
    pos_ret = [s.actual_return for s in all_samples if s.label_binary == 1]
    neg_ret = [s.actual_return for s in all_samples if s.label_binary == 0]
    avg_pos = sum(pos_ret) / len(pos_ret) if pos_ret else 0
    avg_neg = sum(neg_ret) / len(neg_ret) if neg_ret else 0
    print(f"正样本平均收益: {avg_pos:.2%}, 负样本平均收益: {avg_neg:.2%}")
    
    # 第五步：保存样本
    output_path = f'data/training/n_shape_samples_hd{HOLD_DAYS}_pt{int(PROFIT_THRESHOLD*100)}.pkl.gz'
    with gzip.open(output_path, 'wb') as f:
        pickle.dump(all_samples, f)
    print(f"\n样本已保存到: {output_path}")
    
    # 第六步：统计成功样本的T+1开盘价分布（为买入价区间提供依据）
    print("\n第六步：分析买入价区间...")
    success_samples = [s for s in all_samples if s.label_binary == 1]
    fail_samples = [s for s in all_samples if s.label_binary == 0]
    
    # 计算买入价相对T日收盘价的比率
    def analyze_buy_zone(samples, name):
        if not samples:
            return
        ratios = [(s.t1_open - s.t_close) / s.t_close for s in samples]
        ratios.sort()
        n = len(ratios)
        print(f"\n{name}样本 T+1开盘价相对T收盘的分布:")
        print(f"  数量: {n}")
        print(f"  最小: {ratios[0]:+.2%}, 最大: {ratios[-1]:+.2%}")
        print(f"  均值: {sum(ratios)/n:+.2%}")
        print(f"  中位数: {ratios[n//2]:+.2%}")
        print(f"  25分位: {ratios[n//4]:+.2%}")
        print(f"  75分位: {ratios[3*n//4]:+.2%}")
        print(f"  10分位: {ratios[n//10]:+.2%}")
        print(f"  90分位: {ratios[9*n//10]:+.2%}")
        
        # 统计不同买入区间内的成功率
        print(f"\n  不同买入区间的成功率:")
        for low, high in [(-0.05, -0.02), (-0.02, 0.0), (0.0, 0.02), (0.02, 0.05), (0.05, 0.10)]:
            in_zone = [s for s in samples if low <= (s.t1_open - s.t_close) / s.t_close < high]
            total_in_zone = len([s for s in all_samples if low <= (s.t1_open - s.t_close) / s.t_close < high])
            if total_in_zone > 0:
                print(f"    区间 [{low:+.0%}, {high:+.0%}): 样本{total_in_zone}, 成功{len(in_zone)}, 成功率 {len(in_zone)/total_in_zone:.1%}")
    
    analyze_buy_zone(success_samples, "成功")
    analyze_buy_zone(fail_samples, "失败")
    
    # 更精细的买入价区间分析：基于T日收盘价的分位数区间
    print("\n  基于T日特征的成功率分析:")
    
    # 按回调深度分组
    def group_by_feature(samples, extractor, bins, labels):
        result = {}
        for s in samples:
            val = extractor(s)
            for i, (low, high) in enumerate(bins):
                if low <= val < high:
                    result.setdefault(labels[i], []).append(s)
                    break
        return result
    
    depth_bins = [(-0.20, -0.10), (-0.10, -0.06), (-0.06, -0.03), (-0.03, 0.0)]
    depth_labels = ['深度回调(10-20%)', '中度回调(6-10%)', '浅度回调(3-6%)', '微回调(0-3%)']
    
    depth_groups = group_by_feature(all_samples, lambda s: s.raw_features.pullback_depth, depth_bins, depth_labels)
    for label, group in depth_groups.items():
        if not group:
            continue
        pos_cnt = sum(1 for s in group if s.label_binary == 1)
        print(f"    {label}: 样本{len(group)}, 成功{pos_cnt}, 成功率 {pos_cnt/len(group):.1%}")
    
    # 按反包力度分组
    rebound_bins = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 1.0)]
    rebound_labels = ['弱反包(0-2%)', '中反包(2-5%)', '强反包(5-10%)', '超强反包(10%+)']
    
    rebound_groups = group_by_feature(all_samples, lambda s: s.raw_features.rebound_ret, rebound_bins, rebound_labels)
    for label, group in rebound_groups.items():
        if not group:
            continue
        pos_cnt = sum(1 for s in group if s.label_binary == 1)
        print(f"    {label}: 样本{len(group)}, 成功{pos_cnt}, 成功率 {pos_cnt/len(group):.1%}")
    
    # 按量能特征分组
    vol_bins = [(0.0, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 5.0)]
    vol_labels = ['缩量反包(<0.8x)', '平量反包(0.8-1.0x)', '放量反包(1.0-1.3x)', '巨量反包(1.3x+)']
    
    vol_groups = group_by_feature(all_samples, lambda s: s.raw_features.rebound_vol_vs_limit, vol_bins, vol_labels)
    for label, group in vol_groups.items():
        if not group:
            continue
        pos_cnt = sum(1 for s in group if s.label_binary == 1)
        print(f"    {label}: 样本{len(group)}, 成功{pos_cnt}, 成功率 {pos_cnt/len(group):.1%}")


if __name__ == '__main__':
    main()
