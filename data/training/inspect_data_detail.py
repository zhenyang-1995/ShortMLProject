"""Detailed inspection of training data structures"""
import sys
import os
import gzip
import json
import pickle
import numpy as np

sys.path.insert(0, r"D:\ShortMLProject\src")
sys.path.insert(0, r"D:\ShortMLProject")

# Pre-import and alias modules so pickle can unpickle classes
import importlib
for mod_name in ['src.models', 'src.features', 'src.pipeline', 'src.data', 'src.backtest', 'src.technical', 'src.market_regime']:
    try:
        mod = importlib.import_module(mod_name)
        short = mod_name.split('.', 1)[1]
        sys.modules[short] = sys.modules[mod_name]
    except Exception:
        pass

base_dir = r"D:\ShortMLProject\data\training"

# Load sample files
paths = {
    "root": os.path.join(base_dir, "training_samples.pkl.gz"),
    "sh_sz_clean": os.path.join(base_dir, "sh_sz_clean", "training_samples.pkl.gz"),
    "min5_500": os.path.join(base_dir, "min5_500", "training_samples.pkl.gz"),
}

print("=" * 80)
print("TRAININGSAMPLE CLASS DEFINITION")
print("=" * 80)
from models.ranker import TrainingSample
import inspect
print(inspect.getsource(TrainingSample))

print("\n" + "=" * 80)
print("RANKER MODEL FILES")
print("=" * 80)
for fname in ["ranker_200stocks.pkl", "ranker_clean.pkl"]:
    fpath = os.path.join(base_dir, fname)
    print(f"\n--- {fname} ---")
    with open(fpath, "rb") as f:
        data = pickle.load(f)
    print(f"Keys: {list(data.keys())}")
    print(f"Params: {data['params']}")
    print(f"Train range: {data['train_start']} ~ {data['train_end']}")
    print(f"Feature names ({len(data['feature_names'])}):")
    for i, name in enumerate(data['feature_names']):
        print(f"  {i:2d}: {name}")
    # Try to get feature importance from LightGBM booster
    model = data['model']
    if hasattr(model, 'feature_importance'):
        try:
            imp = model.feature_importance(importance_type='gain')
            print(f"Feature importance (gain):")
            for i, (name, val) in enumerate(zip(data['feature_names'], imp)):
                print(f"  {i:2d}: {name:25s} = {val:.2f}")
        except Exception as e:
            print(f"Could not get feature importance: {e}")

print("\n" + "=" * 80)
print("TRAINING SAMPLES STRUCTURE")
print("=" * 80)
for label, path in paths.items():
    print(f"\n--- {label}: {path} ---")
    with gzip.open(path, "rb") as f:
        data = pickle.load(f)
    print(f"Total samples: {len(data)}")
    # Collect some stats
    pos_count = sum(1 for s in data if s.label_binary == 1)
    print(f"Positive samples: {pos_count} ({pos_count/len(data)*100:.2f}%)")

    # Look at first few samples
    for idx in range(min(3, len(data))):
        s = data[idx]
        print(f"\nSample {idx}:")
        print(f"  code={s.code}, date={s.date}, query_id={s.query_id}")
        print(f"  label_binary={s.label_binary}, label_rank={s.label_rank}, actual_return={s.actual_return:.4f}")
        print(f"  features shape={s.features.shape}, dtype={s.features.dtype}")
        print(f"  features values: {np.round(s.features, 4)}")

    # Check feature dimension consistency
    dims = set(s.features.shape[0] for s in data)
    print(f"Feature dimensions seen: {dims}")
    # Check query_id range
    qids = set(s.query_id for s in data)
    print(f"Query ID range: {min(qids)} ~ {max(qids)}, unique count={len(qids)}")

print("\n" + "=" * 80)
print("GRID SEARCH RESULTS DETAIL")
print("=" * 80)
with open(os.path.join(base_dir, "grid_search_results.json"), "r", encoding="utf-8") as f:
    gs = json.load(f)
print(f"Best params: {gs['best_params']}")
print(f"Best score: {gs['best_score']}")
print(f"All results count: {len(gs['all_results'])}")
for r in gs['all_results'][:5]:
    print(f"  {r}")

print("\nDone.")
