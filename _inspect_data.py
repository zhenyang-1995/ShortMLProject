import sys
sys.path.insert(0, r'D:\ShortMLProject\src')
import pickle, gzip

# Inspect training samples
with gzip.open(r'D:\ShortMLProject\data\training\training_samples.pkl.gz', 'rb') as f:
    samples = pickle.load(f)
print('=== training_samples.pkl.gz ===')
print('Type:', type(samples))
print('Length:', len(samples))
if len(samples) > 0:
    s = samples[0]
    print('Sample type:', type(s))
    if hasattr(s, '__dict__'):
        print('Sample fields:', list(s.__dict__.keys()))
        for k, v in s.__dict__.items():
            if k == 'features':
                print('  ', k, ': shape=', getattr(v, 'shape', len(v)), ', dtype=', getattr(v, 'dtype', type(v)), sep='')
                print('  first 5 values:', v[:5] if hasattr(v, '__getitem__') else v)
            else:
                print('  ', k, ': ', v, sep='')
    if hasattr(s, '__dataclass_fields__'):
        print('Dataclass fields:', list(s.__dataclass_fields__.keys()))

# Inspect ranker model
print()
print('=== ranker_200stocks.pkl ===')
with open(r'D:\ShortMLProject\data\training\ranker_200stocks.pkl', 'rb') as f:
    ranker = pickle.load(f)
print('Type:', type(ranker))
if isinstance(ranker, dict):
    print('Keys:', list(ranker.keys()))
    for k, v in ranker.items():
        print('  ', k, ': ', type(v), sep='')
    model = ranker.get('model')
    if model is not None:
        print('  model type:', type(model))
        if hasattr(model, 'num_features'):
            print('  num_features:', model.num_features())
        if hasattr(model, 'feature_name'):
            fn = model.feature_name()
            print('  feature_names count:', len(fn))
            print('  feature_names:', fn)
        if hasattr(model, 'best_iteration'):
            print('  best_iteration:', model.best_iteration)
