"""Inspect training data files in D:\ShortMLProject\data\training"""
import sys
import os
import gzip
import json
import pickle
import importlib

# Add project paths so custom modules can be unpickled.
# The project code uses imports like 'from backtest.exit_manager import ...'
# so src/ must be on path. Also add root for any top-level imports.
sys.path.insert(0, r"D:\ShortMLProject\src")
sys.path.insert(0, r"D:\ShortMLProject")

# The pickle files may have been saved with bare module names like 'models',
# 'features', etc. Pre-import them via src.* and alias.
try:
    import src.models
    sys.modules['models'] = sys.modules['src.models']
except Exception as e:
    print(f"Warning: could not alias models: {e}", file=sys.stderr)

for mod_name in ['src.features', 'src.pipeline', 'src.data', 'src.backtest', 'src.technical', 'src.market_regime']:
    try:
        mod = importlib.import_module(mod_name)
        short = mod_name.split('.', 1)[1]
        sys.modules[short] = sys.modules[mod_name]
    except Exception:
        pass

base_dir = r"D:\ShortMLProject\data\training"


class RedirectUnpickler(pickle.Unpickler):
    """Custom unpickler that redirects 'models' -> 'src.models' etc."""
    def find_class(self, module, name):
        redirects = {
            'models': 'src.models',
            'features': 'src.features',
            'pipeline': 'src.pipeline',
            'data': 'src.data',
        }
        if module in redirects:
            module = redirects[module]
        return super().find_class(module, name)


def safe_load_pkl(path):
    """Try loading with standard pickle first, then custom unpickler."""
    with open(path, "rb") as f:
        if path.endswith('.gz'):
            f = gzip.GzipFile(fileobj=f)
        try:
            return pickle.load(f)
        except ModuleNotFoundError:
            f.seek(0)
            return RedirectUnpickler(f).load()


def inspect_sample_file(label, path):
    print("\n" + "=" * 80)
    print(f"{label}: {path}")
    print("=" * 80)
    try:
        data = safe_load_pkl(path)
    except Exception as e:
        print(f"ERROR loading: {e}")
        import traceback
        traceback.print_exc()
        return

    print(f"Type: {type(data)}")
    if isinstance(data, list):
        print(f"Length: {len(data)}")
        if len(data) > 0:
            sample = data[0]
            print(f"\nFirst sample type: {type(sample)}")
            if isinstance(sample, dict):
                print(f"Keys: {list(sample.keys())}")
                for k, v in sample.items():
                    if hasattr(v, 'shape'):
                        print(f"  {k}: shape={v.shape}, dtype={getattr(v, 'dtype', type(v))}, sample={v.flatten()[:5] if hasattr(v, 'flatten') else v}")
                    elif isinstance(v, (list, tuple)) and len(v) > 0:
                        print(f"  {k}: type={type(v)}, len={len(v)}, first_elem_type={type(v[0])}")
                    else:
                        print(f"  {k}: type={type(v)}, value={v}")
            elif isinstance(sample, (list, tuple)):
                print(f"First sample length: {len(sample)}")
                for i, v in enumerate(sample):
                    if hasattr(v, 'shape'):
                        print(f"  [{i}] shape={v.shape}, dtype={getattr(v, 'dtype', type(v))}")
                    else:
                        print(f"  [{i}] type={type(v)}, value={v}")
            else:
                print(f"First sample: {sample}")
    elif isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        for k, v in list(data.items())[:5]:
            print(f"  {k}: type={type(v)}")
    else:
        print(f"Data preview: {data}")


# 1. Root training_samples.pkl.gz
inspect_sample_file("1. INSPECTING training_samples.pkl.gz (root)",
                    os.path.join(base_dir, "training_samples.pkl.gz"))

# 2. ranker_200stocks.pkl
print("\n" + "=" * 80)
print("2. INSPECTING: ranker_200stocks.pkl")
print("=" * 80)
try:
    with open(os.path.join(base_dir, "ranker_200stocks.pkl"), "rb") as f:
        data = pickle.load(f)
    print(f"Type: {type(data)}")
    if isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        for k, v in data.items():
            if hasattr(v, 'shape'):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
            elif isinstance(v, (list, tuple)):
                print(f"  {k}: type={type(v)}, len={len(v)}")
                if len(v) > 0:
                    print(f"    first elem type: {type(v[0])}, value preview: {v[:3]}")
            elif isinstance(v, dict):
                print(f"  {k}: dict with keys {list(v.keys())[:10]}...")
            else:
                print(f"  {k}: type={type(v)}, value={str(v)[:200]}")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()

# 3. ranker_clean.pkl
print("\n" + "=" * 80)
print("3. INSPECTING: ranker_clean.pkl")
print("=" * 80)
try:
    with open(os.path.join(base_dir, "ranker_clean.pkl"), "rb") as f:
        data = pickle.load(f)
    print(f"Type: {type(data)}")
    if isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        for k, v in data.items():
            if hasattr(v, 'shape'):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}")
            elif isinstance(v, (list, tuple)):
                print(f"  {k}: type={type(v)}, len={len(v)}")
            elif isinstance(v, dict):
                print(f"  {k}: dict with keys {list(v.keys())[:10]}...")
            else:
                print(f"  {k}: type={type(v)}, value={str(v)[:200]}")
except Exception as e:
    print(f"ERROR: {e}")

# 4. stats.txt root
print("\n" + "=" * 80)
print("4. INSPECTING: stats.txt (root)")
print("=" * 80)
try:
    with open(os.path.join(base_dir, "stats.txt"), "r", encoding="utf-8") as f:
        print(f.read())
except Exception as e:
    print(f"ERROR: {e}")

# 5. grid_search_results.json
print("\n" + "=" * 80)
print("5. INSPECTING: grid_search_results.json")
print("=" * 80)
try:
    with open(os.path.join(base_dir, "grid_search_results.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Type: {type(data)}")
    if isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        for k, v in data.items():
            print(f"  {k}: type={type(v)}")
        if 'best_params' in data:
            print(f"  best_params details: {data['best_params']}")
        if 'best_score' in data:
            print(f"  best_score details: {data['best_score']}")
    elif isinstance(data, list):
        print(f"Length: {len(data)}")
        if len(data) > 0:
            print(f"First item: {data[0]}")
except Exception as e:
    print(f"ERROR: {e}")

# 6. sh_sz_clean/training_samples.pkl.gz
inspect_sample_file("6. INSPECTING sh_sz_clean/training_samples.pkl.gz",
                    os.path.join(base_dir, "sh_sz_clean", "training_samples.pkl.gz"))

# 7. min5_500/training_samples.pkl.gz
inspect_sample_file("7. INSPECTING min5_500/training_samples.pkl.gz",
                    os.path.join(base_dir, "min5_500", "training_samples.pkl.gz"))

# 8. min5_500/stats.txt
print("\n" + "=" * 80)
print("8. INSPECTING: min5_500/stats.txt")
print("=" * 80)
try:
    with open(os.path.join(base_dir, "min5_500", "stats.txt"), "r", encoding="utf-8") as f:
        print(f.read())
except Exception as e:
    print(f"ERROR: {e}")

# 9. sh_sz_clean/stats.txt
print("\n" + "=" * 80)
print("9. INSPECTING: sh_sz_clean/stats.txt")
print("=" * 80)
try:
    with open(os.path.join(base_dir, "sh_sz_clean", "stats.txt"), "r", encoding="utf-8") as f:
        print(f.read())
except Exception as e:
    print(f"ERROR: {e}")

print("\nDone.")
