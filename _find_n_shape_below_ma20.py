# -*- coding: utf-8 -*-
"""
找出2026年4月跌破MA20的N字反包个股

筛选条件：
- 主板个股（600/601/603/605/000/001/002/003）
- 2026年4月某日处于N字反包结构
- price_vs_ma20 < 1.0（跌破或贴近MA20）
- 活跃度：近20日平均成交额>=3000万
"""
import sys, gzip, pickle, json, warnings
from datetime import date
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from features.n_shape_features import NShapeFeatureExtractor, NShapeFeatures


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def is_main_board(code):
    if code.startswith(('sh_', 'sz_')):
        code = code[3:]
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')):
        return True
    return False


def main():
    cache_dir = Path('data/cache')
    target_month = 4
    target_year = 2026
    
    print(f"=== 扫描 {target_year}年{target_month}月 跌破MA20的N字反包个股 ===\n")
    
    # 加载股票名称
    stock_names = {}
    try:
        with open('data/stock_names.json', 'r', encoding='utf-8') as f:
            stock_names = json.load(f)
    except Exception:
        pass
    
    # 加载模型
    model = None
    model_path = Path('data/training/n_shape_ranker.pkl')
    if model_path.exists():
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
            model = data['model']
    
    extractor = NShapeFeatureExtractor()
    results = []
    
    day_files = [p for p in cache_dir.glob('*_day.pkl.gz') if is_main_board(p.stem)]
    print(f"共 {len(day_files)} 个主板个股缓存，开始扫描...\n")
    
    for idx, df in enumerate(day_files):
        if idx % 500 == 0 and idx > 0:
            print(f"  已扫描 {idx}/{len(day_files)} 只，找到 {len(results)} 个信号...")
        
        code = df.stem.replace('_day', '').replace('sh_', '').replace('sz_', '')
        
        try:
            day_bars = load_bars(df)
            if len(day_bars) < 60:
                continue
            
            # 活跃度过滤
            recent_amount = [b.amount for b in day_bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 30_000_000:
                continue
            
            # 扫描2026年4月的每个交易日
            for t_idx in range(30, len(day_bars) - 4):
                target_date = day_bars[t_idx].dt.date() if hasattr(day_bars[t_idx].dt, 'date') else day_bars[t_idx].dt
                
                # 只处理2026年4月
                if target_date.year != target_year or target_date.month != target_month:
                    continue
                
                # 加载5分钟数据
                min5_file = df.parent / df.name.replace('_day', '_min5')
                min5_bars = []
                if min5_file.exists():
                    try:
                        min5_bars = load_bars(min5_file)
                    except Exception:
                        pass
                
                nf = extractor.extract(code, day_bars, min5_bars if min5_bars else None, target_date, None)
                if nf is None:
                    continue
                
                # 关键筛选：跌破或贴近MA20
                if nf.price_vs_ma20 >= 1.0:
                    continue
                
                # 模型打分
                score = 0.0
                if model is not None:
                    X = nf.to_vector().reshape(1, -1)
                    score = float(model.predict(X)[0])
                
                # 计算次日买入区间
                buy_zone_low = nf.t_close * 0.985
                buy_zone_high = nf.t_close * 1.005
                
                # 计算次日实际收益（用于验证）
                t1_bar = day_bars[t_idx + 1]
                t2_bar = day_bars[t_idx + 2] if t_idx + 2 < len(day_bars) else None
                t3_bar = day_bars[t_idx + 3] if t_idx + 3 < len(day_bars) else None
                
                # 持有3天收益
                entry_price = t1_bar.open * 1.001
                exit_price = day_bars[min(t_idx + 3, len(day_bars) - 1)].close * 0.999
                actual_return = (exit_price - entry_price) / entry_price - 0.006
                
                results.append({
                    'code': code,
                    'name': stock_names.get(code, ''),
                    'date': str(target_date),
                    'score': round(score, 4),
                    'price_vs_ma20': round(nf.price_vs_ma20, 3),
                    'limit_date': str(nf.limit_up_date) if nf.limit_up_date else '',
                    'limit_close': nf.limit_close,
                    'pullback_depth': round(nf.pullback_depth, 4),
                    'pullback_days': nf.pullback_days,
                    't_close': nf.t_close,
                    't_open': nf.t_open,
                    'rebound_ret': round(nf.rebound_ret, 4),
                    'rebound_body_pct': round(nf.rebound_body_pct, 4),
                    'buy_zone_low': round(buy_zone_low, 2),
                    'buy_zone_high': round(buy_zone_high, 2),
                    't1_open': t1_bar.open,
                    't1_high': t1_bar.high,
                    't1_low': t1_bar.low,
                    't1_close': t1_bar.close,
                    'actual_return_3d': round(actual_return, 4),
                    'alignment_score': nf.alignment_score,
                    'vol_ratio': round(nf.rebound_vol_vs_limit, 2),
                })
                
        except Exception as e:
            pass
    
    print(f"\n总计找到 {len(results)} 个跌破MA20的N字反包信号\n")
    
    if len(results) == 0:
        print("未找到符合条件的个股")
        return
    
    # 按日期排序
    results.sort(key=lambda x: x['date'])
    
    # 输出结果
    print("=" * 160)
    print(f"{'代码':<10} {'名称':<10} {'信号日':<12} {'涨停日':<12} {'分数':<8} {'MA20位置':<10} {'回调深度':<10} {'T日收':<8} {'次日开盘':<8} {'买入区间':<22} {'3天收益':<10} {'共振':<6}")
    print("=" * 160)
    
    for r in results:
        name = r['name'] if r['name'] else '-'
        print(f"{r['code']:<10} {name:<10} {r['date']:<12} {r['limit_date']:<12} {r['score']:<8.4f} "
              f"{r['price_vs_ma20']:<10.3f} {r['pullback_depth']:<10.2%} {r['t_close']:<8.2f} "
              f"{r['t1_open']:<8.2f} [{r['buy_zone_low']:.2f}, {r['buy_zone_high']:.2f}]  "
              f"{r['actual_return_3d']:<10.2%} {r['alignment_score']:<6}")
    
    # 保存到文件
    output_file = f'n_shape_below_ma20_{target_year}{target_month:02d}.txt'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"{target_year}年{target_month}月 跌破MA20的N字反包个股\n")
        f.write(f"总计: {len(results)} 个信号\n")
        f.write("=" * 160 + "\n")
        f.write(f"{'代码':<10} {'名称':<10} {'信号日':<12} {'涨停日':<12} {'分数':<8} {'MA20位置':<10} {'回调深度':<10} {'T日收':<8} {'次日开盘':<8} {'买入区间':<22} {'3天收益':<10} {'共振':<6}\n")
        f.write("=" * 160 + "\n")
        for r in results:
            name = r['name'] if r['name'] else '-'
            f.write(f"{r['code']:<10} {name:<10} {r['date']:<12} {r['limit_date']:<12} {r['score']:<8.4f} "
                    f"{r['price_vs_ma20']:<10.3f} {r['pullback_depth']:<10.2%} {r['t_close']:<8.2f} "
                    f"{r['t1_open']:<8.2f} [{r['buy_zone_low']:.2f}, {r['buy_zone_high']:.2f}]  "
                    f"{r['actual_return_3d']:<10.2%} {r['alignment_score']:<6}\n")
    
    print(f"\n结果已保存到: {output_file}")
    
    # 统计
    pos = sum(1 for r in results if r['actual_return_3d'] >= 0.03)
    print(f"\n胜率统计: 正样本 {pos}/{len(results)} = {pos/len(results):.1%}")
    if pos > 0:
        avg_pos = sum(r['actual_return_3d'] for r in results if r['actual_return_3d'] >= 0.03) / pos
        print(f"正样本平均收益: {avg_pos:.2%}")
    neg = len(results) - pos
    if neg > 0:
        avg_neg = sum(r['actual_return_3d'] for r in results if r['actual_return_3d'] < 0.03) / neg
        print(f"负样本平均收益: {avg_neg:.2%}")


if __name__ == '__main__':
    main()
