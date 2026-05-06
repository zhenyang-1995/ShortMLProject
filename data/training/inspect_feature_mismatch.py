"""Investigate feature dimension mismatch between model and samples"""
import sys
import os
import gzip
import pickle
import numpy as np

sys.path.insert(0, r"D:\ShortMLProject\src")
sys.path.insert(0, r"D:\ShortMLProject")

import importlib
for mod_name in ['src.models', 'src.features', 'src.pipeline', 'src.data', 'src.backtest', 'src.technical', 'src.market_regime']:
    try:
        mod = importlib.import_module(mod_name)
        short = mod_name.split('.', 1)[1]
        sys.modules[short] = sys.modules[mod_name]
    except Exception:
        pass

base_dir = r"D:\ShortMLProject\data\training"

# Load model feature names
with open(os.path.join(base_dir, "ranker_200stocks.pkl"), "rb") as f:
    ranker = pickle.load(f)
model_features = ranker['feature_names']
print("Model feature_names (30):")
for i, name in enumerate(model_features):
    print(f"  {i:2d}: {name}")

# Load a sample from each file and compare
paths = {
    "root": os.path.join(base_dir, "training_samples.pkl.gz"),
    "sh_sz_clean": os.path.join(base_dir, "sh_sz_clean", "training_samples.pkl.gz"),
    "min5_500": os.path.join(base_dir, "min5_500", "training_samples.pkl.gz"),
}

print("\n" + "=" * 80)
print("FEATURE DIMENSION COMPARISON")
print("=" * 80)

for label, path in paths.items():
    with gzip.open(path, "rb") as f:
        data = pickle.load(f)
    s = data[0]
    feat = s.features
    print(f"\n{label}: features.shape={feat.shape}")
    print(f"  values: {np.round(feat, 4)}")
    if len(feat) == len(model_features):
        print(f"  -> Matches model feature count ({len(model_features)})")
    else:
        print(f"  -> MISMATCH! model has {len(model_features)} names, sample has {len(feat)} values")

# Check if there are any cached feature files or other training artifacts
print("\n" + "=" * 80)
print("OTHER FILES IN data/")
print("=" * 80)
for root, dirs, files in os.walk(r"D:\ShortMLProject\data"):
    # skip __pycache__
    dirs[:] = [d for d in dirs if d != '__pycache__']
    for f in files:
        fpath = os.path.join(root, f)
        relpath = os.path.relpath(fpath, r"D:\ShortMLProject\data")
        size = os.path.getsize(fpath)
        print(f"  {relpath:60s} {size:>15,} bytes")

print("\nDone.")
