"""
Test ML Ranker Training Pipeline
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from datetime import date
from data.tdx_parser import read_day, read_min5
from features.feature_engine import FeatureEngine
from features.label_builder import LabelBuilder
from models.ranker import DatasetBuilder, LightGBMRanker, TimeSeriesCV, evaluate_ranker


def test_dataset_builder():
    """Test dataset building from real data"""
    print("=" * 60)
    print("Test 1: Dataset Builder")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')

    builder = DatasetBuilder()
    samples = builder.build([{
        'code': '600000',
        'day_bars': day_bars,
        'min5_bars': min5_bars,
    }])

    print("Total samples: %d" % len(samples))
    if not samples:
        print("[SKIP] No samples generated")
        return []

    print("First sample:")
    s = samples[0]
    print("  Date: %s, Code: %s" % (s.date, s.code))
    print("  Features shape: %s" % (s.features.shape,))
    print("  Binary label: %d, Rank label: %d" % (s.label_binary, s.label_rank))
    print("  Actual return: %.2f%%" % (s.actual_return * 100))
    print("  Query ID: %d" % s.query_id)

    # Check label distribution
    pos = sum(1 for s in samples if s.label_binary == 1)
    print("\nLabel distribution: %d positive / %d total (%.1f%%)" % (
        pos, len(samples), pos / len(samples) * 100))

    print("[PASS] Dataset builder OK\n")
    return samples


def test_ranker_training():
    """Test LightGBM ranker training"""
    print("=" * 60)
    print("Test 2: Ranker Training")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')

    builder = DatasetBuilder()
    samples = builder.build([{
        'code': '600000',
        'day_bars': day_bars,
        'min5_bars': min5_bars,
    }])

    if len(samples) < 50:
        print("[SKIP] Insufficient samples (%d) for training" % len(samples))
        return

    # Simple train/val split (80/20 by time)
    split_idx = int(len(samples) * 0.8)
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]

    print("Train: %d, Val: %d" % (len(train_samples), len(val_samples)))

    ranker = LightGBMRanker()
    history = ranker.fit(train_samples, val_samples, num_boost_round=50)

    print("Best iteration: %d" % history['best_iteration'])
    print("Top 5 important features:")
    imp = history['feature_importance']
    sorted_imp = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:5]
    for name, score in sorted_imp:
        print("  %s: %d" % (name, score))

    # Evaluate
    metrics = evaluate_ranker(ranker, val_samples)
    print("\nValidation metrics:")
    print("  Top-1 accuracy: %.1f%%" % (metrics['top1_accuracy'] * 100))
    print("  Top-3 pos rate: %.1f%%" % (metrics['top3_positive_rate'] * 100))

    print("[PASS] Ranker training OK\n")
    return ranker, samples


def test_time_series_cv():
    """Test time-series cross-validation"""
    print("=" * 60)
    print("Test 3: Time-Series Cross-Validation")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')

    builder = DatasetBuilder()
    samples = builder.build([{
        'code': '600000',
        'day_bars': day_bars,
        'min5_bars': min5_bars,
    }])

    if len(samples) < 100:
        print("[SKIP] Insufficient samples (%d) for CV" % len(samples))
        return

    cv = TimeSeriesCV(n_splits=3, purge_gap=5)

    fold = 0
    for train, val in cv.split(samples):
        fold += 1
        print("Fold %d: train=%d, val=%d" % (fold, len(train), len(val)))

        train_dates = [s.date for s in train]
        val_dates = [s.date for s in val]
        print("  Train range: %s to %s" % (min(train_dates), max(train_dates)))
        print("  Val range:   %s to %s" % (min(val_dates), max(val_dates)))

        # Verify no overlap
        overlap = set(train_dates) & set(val_dates)
        assert len(overlap) == 0, "Train/val overlap detected!"

        # Verify chronological order
        assert max(train_dates) < min(val_dates), "Val before train!"

    print("[PASS] Time-series CV OK\n")


def test_model_save_load():
    """Test model persistence"""
    print("=" * 60)
    print("Test 4: Model Save/Load")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')

    builder = DatasetBuilder()
    samples = builder.build([{
        'code': '600000',
        'day_bars': day_bars,
        'min5_bars': min5_bars,
    }])

    if len(samples) < 50:
        print("[SKIP] Insufficient samples")
        return

    ranker = LightGBMRanker()
    ranker.fit(samples[:int(len(samples)*0.8)], num_boost_round=20)

    # Predict before save
    score1 = ranker.predict(samples[-1].features)

    # Save and load
    path = r"D:\ShortMLProject\data\cache\test_ranker.pkl"
    ranker.save(path)

    ranker2 = LightGBMRanker()
    ranker2.load(path)

    # Predict after load
    score2 = ranker2.predict(samples[-1].features)

    print("Score before save: %.4f" % score1)
    print("Score after load:  %.4f" % score2)
    assert abs(score1 - score2) < 1e-6, "Save/load mismatch!"

    print("[PASS] Model persistence OK\n")


def test_multi_stock_training():
    """Test training with multiple stocks"""
    print("=" * 60)
    print("Test 5: Multi-Stock Training")
    print("=" * 60)

    # Use stocks that have both day and 5-min data
    # For now, 600000 and 000001 (index)
    stocks = []
    for code, market in [('600000', 'sh'), ('000001', 'sh')]:
        try:
            day_bars = read_day(code, market)
            min5_bars = read_min5(code, market)
            stocks.append({
                'code': code,
                'day_bars': day_bars,
                'min5_bars': min5_bars,
            })
            print("Loaded %s: %d day bars, %d min5 bars" % (code, len(day_bars), len(min5_bars)))
        except Exception as e:
            print("Skip %s: %s" % (code, e))

    if len(stocks) < 1:
        print("[SKIP] No stocks available")
        return

    builder = DatasetBuilder()
    samples = builder.build(stocks)

    print("\nTotal samples: %d" % len(samples))
    pos = sum(1 for s in samples if s.label_binary == 1)
    print("Positive: %d (%.1f%%)" % (pos, pos / max(len(samples), 1) * 100))

    if len(samples) < 50:
        print("[SKIP] Insufficient samples")
        return

    split = int(len(samples) * 0.8)
    train, val = samples[:split], samples[split:]

    ranker = LightGBMRanker()
    history = ranker.fit(train, val, num_boost_round=50)

    metrics = evaluate_ranker(ranker, val)
    print("\nValidation:")
    print("  Top-1 accuracy: %.1f%%" % (metrics['top1_accuracy'] * 100))
    print("  Top-3 pos rate: %.1f%%" % (metrics['top3_positive_rate'] * 100))

    print("[PASS] Multi-stock training OK\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("ML Ranker Test Suite")
    print("=" * 60 + "\n")

    try:
        test_dataset_builder()
        test_ranker_training()
        test_time_series_cv()
        test_model_save_load()
        test_multi_stock_training()

        print("=" * 60)
        print("[SUCCESS] All ML ranker tests passed!")
        print("=" * 60)

    except Exception as e:
        print("\n[FAIL] Test failed: %s" % e)
        import traceback
        traceback.print_exc()
        sys.exit(1)
