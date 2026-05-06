"""Inspect a cache file"""
import sys, gzip, pickle, os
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

# Inspect one day cache and one min5 cache
for fname in [r"D:\ShortMLProject\data\cache\sh_000001_day.pkl.gz", r"D:\ShortMLProject\data\cache\sh_000001_min5.pkl.gz"]:
    print(f"\n{'='*60}")
    print(f"File: {fname}")
    print('='*60)
    with gzip.open(fname, "rb") as f:
        data = pickle.load(f)
    print(f"Type: {type(data)}")
    if hasattr(data, '__len__'):
        print(f"Length: {len(data)}")
    if isinstance(data, list) and len(data) > 0:
        first = data[0]
        print(f"First element type: {type(first)}")
        if hasattr(first, '__dict__'):
            print(f"First element attrs: {list(first.__dict__.keys())}")
            for k, v in first.__dict__.items():
                print(f"  {k}: {v}")
        else:
            print(f"First element: {first}")
    elif isinstance(data, dict):
        print(f"Keys: {list(data.keys())[:10]}")
    else:
        print(f"Data: {data}")
