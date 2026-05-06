# -*- coding: utf-8 -*-
"""
训练N字反包选股模型

输入：n_shape_samples_hd3_pt3.pkl.gz
输出：
  - n_shape_ranker.pkl (LightGBM模型)
  - n_shape_analysis.json (特征重要性、买入区间统计)
"""
import sys, gzip, pickle, json, warnings
from datetime import date
from typing import List, Dict, Tuple
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')

from features.n_shape_features import NShapeFeatures

try:
    import lightgbm as lgb
except ImportError:
    print("错误：未安装lightgbm，请先安装")
    sys.exit(1)


def split_train_val(samples, train_ratio=0.8):
    """按时间顺序切分训练集和验证集"""
    samples = sorted(samples, key=lambda x: x['date'])
    n_train = int(len(samples) * train_ratio)
    return samples[:n_train], samples[n_train:]


def prepare_lgb_data(samples):
    """准备LightGBM数据"""
    X = np.stack([np.array(s['features']) for s in samples])
    y = np.array([s['label_rank'] for s in samples], dtype=np.int32)
    y_binary = np.array([s['label_binary'] for s in samples], dtype=np.int32)
    
    # query_id: 按日期分组
    date_to_qid = {}
    qid = 0
    for s in samples:
        d = s['date']
        if d not in date_to_qid:
            date_to_qid[d] = qid
            qid += 1
    group = []
    current_date = None
    current_count = 0
    for s in samples:
        d = s['date']
        if d != current_date:
            if current_count > 0:
                group.append(current_count)
            current_date = d
            current_count = 0
        current_count += 1
    if current_count > 0:
        group.append(current_count)
    
    return X, y, y_binary, group


def train_model(train_samples, val_samples):
    """训练LightGBM排序模型"""
    X_train, y_train, yb_train, group_train = prepare_lgb_data(train_samples)
    X_val, y_val, yb_val, group_val = prepare_lgb_data(val_samples)
    
    feature_names = NShapeFeatures.feature_names()
    
    train_data = lgb.Dataset(X_train, label=y_train, group=group_train, feature_name=feature_names)
    val_data = lgb.Dataset(X_val, label=y_val, group=group_val, feature_name=feature_names, reference=train_data)
    
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [1, 3, 5],
        'learning_rate': 0.03,
        'num_leaves': 31,
        'max_depth': 6,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'min_data_in_leaf': 20,
        'verbose': -1,
    }
    
    print("训练LightGBM LambdaRank模型...")
    model = lgb.train(
        params,
        train_data,
        num_boost_round=200,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
    )
    
    print(f"最佳迭代: {model.best_iteration}")
    return model


def evaluate_model(model, val_samples):
    """评估模型性能"""
    X_val = np.stack([np.array(s['features']) for s in val_samples])
    preds = model.predict(X_val)
    
    # 按日期分组，计算Top1/Top3准确率
    date_groups = {}
    for s, p in zip(val_samples, preds):
        date_groups.setdefault(s['date'], []).append((s, p))
    
    top1_correct = 0
    top1_total = 0
    top3_pos_rate = 0
    top3_total = 0
    
    for d, items in date_groups.items():
        items.sort(key=lambda x: x[1], reverse=True)
        # Top1
        if items[0][0]['label_binary'] == 1:
            top1_correct += 1
        top1_total += 1
        # Top3
        top3 = items[:3]
        pos_in_top3 = sum(1 for s, p in top3 if s['label_binary'] == 1)
        top3_pos_rate += pos_in_top3 / len(top3)
        top3_total += 1
    
    results = {
        'val_samples': len(val_samples),
        'val_dates': len(date_groups),
        'top1_accuracy': top1_correct / top1_total if top1_total > 0 else 0,
        'top3_positive_rate': top3_pos_rate / top3_total if top3_total > 0 else 0,
    }
    return results


def analyze_buy_zones(model, samples):
    """
    分析不同预测分数区间的买入价分布和成功率
    输出：按模型分数分层的买入区间建议
    """
    X = np.stack([np.array(s['features']) for s in samples])
    preds = model.predict(X)
    
    # 按预测分数分层
    combined = list(zip(samples, preds))
    combined.sort(key=lambda x: x[1], reverse=True)
    
    n = len(combined)
    tiers = {
        'top_10pct': combined[:max(1, n//10)],
        'top_20pct': combined[max(1, n//10):max(1, n//5)],
        'middle': combined[max(1, n//5):max(1, 4*n//5)],
        'bottom': combined[max(1, 4*n//5):],
    }
    
    analysis = {}
    for tier_name, tier_items in tiers.items():
        tier_samples = [s for s, p in tier_items]
        
        # 成功率
        pos = sum(1 for s in tier_samples if s['label_binary'] == 1)
        success_rate = pos / len(tier_samples) if tier_samples else 0
        
        # 买入价区间（相对T日收盘）
        ratios = [(s['t1_open'] - s['t_close']) / s['t_close'] for s in tier_samples]
        ratios.sort()
        
        # 最优买入区间：在历史成功样本中，T+1开盘价的分布
        success_in_tier = [s for s in tier_samples if s['label_binary'] == 1]
        success_ratios = [(s['t1_open'] - s['t_close']) / s['t_close'] for s in success_in_tier]
        success_ratios.sort()
        
        analysis[tier_name] = {
            'count': len(tier_samples),
            'success_count': pos,
            'success_rate': round(success_rate, 4),
            'avg_return': round(sum(s['actual_return'] for s in tier_samples) / len(tier_samples), 4) if tier_samples else 0,
            'buy_zone_relative': {
                'min': round(ratios[0], 4) if ratios else 0,
                'max': round(ratios[-1], 4) if ratios else 0,
                'mean': round(sum(ratios) / len(ratios), 4) if ratios else 0,
                'median': round(ratios[len(ratios)//2], 4) if ratios else 0,
                'p25': round(ratios[len(ratios)//4], 4) if ratios else 0,
                'p75': round(ratios[3*len(ratios)//4], 4) if ratios else 0,
            },
            'success_buy_zone_relative': {
                'min': round(success_ratios[0], 4) if success_ratios else 0,
                'max': round(success_ratios[-1], 4) if success_ratios else 0,
                'mean': round(sum(success_ratios) / len(success_ratios), 4) if success_ratios else 0,
                'median': round(success_ratios[len(success_ratios)//2], 4) if success_ratios else 0,
                'p25': round(success_ratios[len(success_ratios)//4], 4) if success_ratios else 0,
                'p75': round(success_ratios[3*len(success_ratios)//4], 4) if success_ratios else 0,
            },
            'max_profit_avg': round(sum(s.get('max_profit_pct', 0) for s in tier_samples) / len(tier_samples), 4) if tier_samples else 0,
            'max_loss_avg': round(sum(s.get('max_loss_pct', 0) for s in tier_samples) / len(tier_samples), 4) if tier_samples else 0,
        }
    
    return analysis


def main():
    import glob
    
    # 查找最新的N字样本文件（优先全市场样本）
    files = glob.glob('data/training/n_shape_fullmarket_*.pkl.gz')
    if not files:
        files = glob.glob('data/training/n_shape_samples_*.pkl.gz')
    if not files:
        print("错误：未找到N字样本文件，请先运行样本构建脚本")
        return
    
    sample_path = max(files, key=lambda x: Path(x).stat().st_mtime)
    print(f"加载样本: {sample_path}")
    
    with gzip.open(sample_path, 'rb') as f:
        samples = pickle.load(f)
    
    print(f"总样本数: {len(samples)}")
    pos = sum(1 for s in samples if s['label_binary'] == 1)
    print(f"正样本: {pos} ({pos/len(samples):.1%}), 负样本: {len(samples)-pos}")
    
    # 切分训练/验证
    train_samples, val_samples = split_train_val(samples, train_ratio=0.8)
    print(f"训练集: {len(train_samples)}, 验证集: {len(val_samples)}")
    
    # 训练
    model = train_model(train_samples, val_samples)
    
    # 评估
    eval_results = evaluate_model(model, val_samples)
    print("\n=== 验证集评估 ===")
    for k, v in eval_results.items():
        print(f"  {k}: {v:.4f}")
    
    # 特征重要性
    print("\n=== 特征重要性 (gain) ===")
    importance = model.feature_importance(importance_type='gain')
    feature_names = NShapeFeatures.feature_names()
    fi = list(zip(feature_names, importance))
    fi.sort(key=lambda x: x[1], reverse=True)
    for name, imp in fi[:20]:
        print(f"  {name}: {imp:.1f}")
    
    # 买入价区间分析
    print("\n=== 买入价区间分析 ===")
    zone_analysis = analyze_buy_zones(model, samples)
    for tier, info in zone_analysis.items():
        print(f"\n{tier} (n={info['count']}, 成功率={info['success_rate']:.1%}, 平均收益={info['avg_return']:.2%}):")
        bz = info['success_buy_zone_relative']
        print(f"  历史成功样本T+1开盘相对T收盘: 均值{bz['mean']:+.2%} 中位{bz['median']:+.2%} 25分位{bz['p25']:+.2%} 75分位{bz['p75']:+.2%}")
        print(f"  建议买入区间: T收盘 × [{1+bz['p25']:.3f}, {1+bz['p75']:.3f}] 即 [{bz['p25']:+.2%}, {bz['p75']:+.2%}]")
    
    # 保存模型
    model_path = 'data/training/n_shape_ranker.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model': model,
            'params': model.params,
            'feature_names': feature_names,
            'best_iteration': model.best_iteration,
        }, f)
    print(f"\n模型已保存: {model_path}")
    
    # 保存分析结果
    analysis = {
        'sample_path': sample_path,
        'total_samples': len(samples),
        'positive_samples': pos,
        'train_samples': len(train_samples),
        'val_samples': len(val_samples),
        'evaluation': eval_results,
        'feature_importance': [(n, float(i)) for n, i in fi],
        'buy_zone_analysis': zone_analysis,
    }
    
    with open('data/training/n_shape_analysis.json', 'w', encoding='utf-8') as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2, default=str)
    print("分析结果已保存: data/training/n_shape_analysis.json")


if __name__ == '__main__':
    main()
