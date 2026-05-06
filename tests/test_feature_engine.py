"""
Test Layer 1-3 Feature Engineering Pipeline
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from datetime import date
from data.tdx_parser import read_day, read_min5
from features.feature_engine import FeatureEngine, extract_for_stock


def test_layer1_only():
    """Test Layer 1 features with daily bars only"""
    print("=" * 60)
    print("Test 1: Layer 1 Features (Daily Only)")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    engine = FeatureEngine()

    fv = engine.extract('600000', day_bars)

    print("Code: %s, Date: %s" % (fv.code, fv.date))
    print("return_1d:        %.4f" % fv.return_1d)
    print("return_5d:        %.4f" % fv.return_5d)
    print("return_accel:     %.4f" % fv.return_accel)
    print("return_zscore_20d:%.4f" % fv.return_zscore_20d)
    print("upper_shadow:     %.4f" % fv.upper_shadow_pct)
    print("lower_shadow:     %.4f" % fv.lower_shadow_pct)
    print("body_pct:         %.4f" % fv.body_pct)
    print("range_pct:        %.4f" % fv.range_pct)
    print("vol_ratio:        %.4f" % fv.vol_ratio)
    print("amount_ratio:     %.4f" % fv.amount_ratio)
    print("vwap_position:    %.4f" % fv.vwap_position)
    print("price_position:   %.4f" % fv.price_position_boll)

    assert fv.return_1d != 0, "return_1d should be set"
    assert fv.vol_ratio > 0, "vol_ratio should be positive"

    print("[PASS] Layer 1 features OK\n")
    return fv


def test_all_layers():
    """Test Layer 1-3 with both daily and 5-min bars"""
    print("=" * 60)
    print("Test 2: Layer 1-3 Features (Daily + 5-Min)")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')
    engine = FeatureEngine()

    fv = engine.extract('600000', day_bars, min5_bars)

    print("Code: %s, Date: %s" % (fv.code, fv.date))
    print("\nLayer 1:")
    print("  return_1d:  %.4f" % fv.return_1d)
    print("  vol_ratio:  %.4f" % fv.vol_ratio)
    print("\nLayer 2:")
    print("  trend_30m:  %d" % fv.trend_30m_bull)
    print("  trend_60m:  %d" % fv.trend_60m_bull)
    print("  alignment:  %d" % fv.alignment_score)
    print("\nLayer 3:")
    print("  morning_thrust:  %.4f" % fv.morning_thrust)
    print("  pressure_ratio:  %.4f" % fv.pressure_ratio)
    print("  vwap_position:   %.4f" % fv.vwap_position)
    print("  morning_vol:     %.4f" % fv.morning_vol)

    assert fv.trend_30m_bull in (0, 1), "trend_30m should be binary"
    assert fv.pressure_ratio > 0, "pressure_ratio should be positive"

    print("[PASS] Layer 1-3 features OK\n")
    return fv


def test_to_dict():
    """Test feature vector serialization"""
    print("=" * 60)
    print("Test 3: Feature Vector Serialization")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')
    engine = FeatureEngine()

    fv = engine.extract('600000', day_bars, min5_bars)
    d = fv.to_dict()

    print("Feature count: %d" % len(d))
    print("Keys: %s" % sorted(d.keys()))

    assert 'code' in d
    assert 'date' in d
    assert 'return_1d' in d
    assert 'pressure_ratio' in d
    assert 'morning_thrust' in d
    assert isinstance(d['trend_30m_bull'], int)

    print("[PASS] Serialization OK\n")


def test_batch_extraction():
    """Test batch extraction for multiple dates"""
    print("=" * 60)
    print("Test 4: Batch Extraction")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')

    fvs = extract_for_stock('600000', day_bars, min5_bars, min_history=30)

    print("Extracted %d feature vectors" % len(fvs))
    if fvs:
        print("First: %s on %s" % (fvs[0].code, fvs[0].date))
        print("Last:  %s on %s" % (fvs[-1].code, fvs[-1].date))

    assert len(fvs) > 0, "Should extract at least one vector"

    print("[PASS] Batch extraction OK\n")


def test_specific_date():
    """Test extraction for a specific historical date"""
    print("=" * 60)
    print("Test 5: Specific Date Extraction")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')
    engine = FeatureEngine()

    target = date(2026, 4, 15)
    fv = engine.extract('600000', day_bars, min5_bars, target)

    if fv:
        print("Date: %s" % fv.date)
        print("return_1d: %.4f" % fv.return_1d)
        print("close_to_high: %.4f" % fv.close_to_high)
    else:
        print("No feature vector (insufficient data)")

    print("[PASS] Specific date OK\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Feature Engineering Pipeline Test Suite")
    print("=" * 60 + "\n")

    try:
        test_layer1_only()
        test_all_layers()
        test_to_dict()
        test_batch_extraction()
        test_specific_date()

        print("=" * 60)
        print("[SUCCESS] All feature engine tests passed!")
        print("=" * 60)

    except Exception as e:
        print("\n[FAIL] Test failed: %s" % e)
        import traceback
        traceback.print_exc()
        sys.exit(1)
