import gzip, pickle, sys
sys.path.insert(0, 'src')

# 定义占位类，让pickle能加载
from dataclasses import dataclass

@dataclass
class NShapeSample:
    pass

with gzip.open('data/training/n_shape_samples_hd3_pt3.pkl.gz', 'rb') as f:
    samples = pickle.load(f)

print(f"加载成功，样本数: {len(samples)}")
print(f"类型: {type(samples)}")
if isinstance(samples, list) and len(samples) > 0:
    print(f"第一项类型: {type(samples[0])}")
    # 转换为纯dict
    if not isinstance(samples[0], dict):
        new_samples = []
        for s in samples:
            new_samples.append({
                'code': s.code,
                'date': str(s.date),
                'features': s.features.tolist() if hasattr(s.features, 'tolist') else list(s.features),
                'feature_names': s.feature_names,
                'label_binary': s.label_binary,
                'label_rank': s.label_rank,
                'actual_return': s.actual_return,
                't1_open': s.t1_open,
                't_close': s.t_close,
                'limit_close': s.limit_close,
                'limit_high': s.limit_high,
                'pullback_low': s.pullback_low,
                'hold_days': s.hold_days,
                'max_profit_pct': s.max_profit_pct,
                'max_loss_pct': s.max_loss_pct,
            })
        with gzip.open('data/training/n_shape_samples_hd3_pt3.pkl.gz', 'wb') as f:
            pickle.dump(new_samples, f)
        print("已转换为纯dict并保存")
    else:
        print("已经是dict格式")
