"""
Test Layer 3 Microstructure Features
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from datetime import datetime, date
from data.tdx_parser import Bar, read_day, read_min5
from features.microstructure import MicrostructureExtractor, extract_for_date


def make_bar(dt, o, h, l, c, vol=100000, amt=1000000):
    return Bar(dt=dt, open=o, high=h, low=l, close=c, amount=amt, vol=vol)


def test_basic_features():
    """Test basic microstructure feature extraction"""
    print("=" * 60)
    print("Test 1: Basic Microstructure Features")
    print("=" * 60)

    # Build a synthetic trading day: 48 bars
    base = datetime(2024, 6, 11, 9, 35)
    bars = []
    for i in range(48):
        dt = base
        if i < 24:
            # Morning: 9:35-11:30
            hour = 9 + (i * 5 + 35) // 60
            minute = (i * 5 + 35) % 60
            if hour == 11 and minute > 30:
                hour = 11
                minute = 30
        else:
            # Afternoon: 13:05-15:00
            j = i - 24
            hour = 13 + (j * 5 + 5) // 60
            minute = (j * 5 + 5) % 60
            if hour == 15 and minute > 0:
                hour = 15
                minute = 0

        dt = datetime(2024, 6, 11, hour, minute)

        # Simulate: open=10, morning rise to 10.5, afternoon pullback to 10.2
        if i < 10:
            o, h, l, c = 10.0 + i*0.05, 10.0 + i*0.05 + 0.02, 10.0 + i*0.05 - 0.01, 10.0 + i*0.05
        elif i < 24:
            o, h, l, c = 10.5, 10.5, 10.3, 10.3
        elif i < 36:
            o, h, l, c = 10.3, 10.4, 10.2, 10.25
        else:
            o, h, l, c = 10.25, 10.3, 10.15, 10.2

        bars.append(make_bar(dt, o, h, l, c, vol=100000 + i*1000))

    extractor = MicrostructureExtractor()
    feat = extractor.extract(bars, prev_close=9.5, is_st=False)

    print(f"Morning thrust:   {feat.morning_thrust:.4f}")
    print(f"Afternoon thrust: {feat.afternoon_thrust:.4f}")
    print(f"Close to high:    {feat.close_to_high:.4f}")
    print(f"Buy pressure:     {feat.buy_pressure:.0f}")
    print(f"Sell pressure:    {feat.sell_pressure:.0f}")
    print(f"Pressure ratio:   {feat.pressure_ratio:.4f}")
    print(f"VWAP position:    {feat.vwap_position:.4f}")
    print(f"VWAP bounces:     {feat.vwap_bounce_count}")
    print(f"Morning vol:      {feat.morning_vol:.4f}")
    print(f"Afternoon vol:    {feat.afternoon_vol:.4f}")

    # Assertions
    assert feat.morning_thrust > 0, "Morning should be positive"
    assert feat.close_to_high < 1.0, "Close should be below high"
    assert feat.pressure_ratio > 0, "Pressure ratio should be positive"
    assert feat.vwap != 0, "VWAP should be calculated"

    print("[PASS] Basic features test passed\n")
    return feat


def test_limit_up_quality():
    """Test limit-up quality detection"""
    print("=" * 60)
    print("Test 2: Limit-Up Quality Detection")
    print("=" * 60)

    prev_close = 10.0
    limit_price = prev_close * 1.10  # 11.0

    # Build bars: limit-up at bar 5 (10:00), open at bar 8, reseal at bar 10
    base = datetime(2024, 6, 11, 9, 35)
    bars = []
    for i in range(48):
        hour = 9 + (i * 5 + 35) // 60
        minute = (i * 5 + 35) % 60
        if hour >= 11 and minute > 30:
            hour = 11
            minute = 30
        if i >= 24:
            j = i - 24
            hour = 13 + (j * 5 + 5) // 60
            minute = (j * 5 + 5) % 60
        dt = datetime(2024, 6, 11, hour, minute)

        if i < 5:
            o, h, l, c = 10.0, 10.5, 10.0, 10.3
        elif i == 5:
            o, h, l, c = 10.3, 11.0, 10.3, 11.0  # First limit-up
        elif i == 6:
            o, h, l, c = 11.0, 11.0, 10.8, 10.8  # Open (broke)
        elif i == 7:
            o, h, l, c = 10.8, 10.9, 10.7, 10.7
        elif i == 8:
            o, h, l, c = 10.7, 11.0, 10.7, 11.0  # Reseal
        elif i == 9:
            o, h, l, c = 11.0, 11.0, 10.9, 11.0
        else:
            o, h, l, c = 11.0, 11.0, 11.0, 11.0

        bars.append(make_bar(dt, o, h, l, c))

    extractor = MicrostructureExtractor()
    feat = extractor.extract(bars, prev_close=prev_close, is_st=False)

    print(f"Limit-up minute:  {feat.limit_up_minute}")
    print(f"Limit style:      {feat.limit_style}")
    print(f"Open count:       {feat.open_count}")
    print(f"Reseal time:      {feat.reseal_time}")

    assert feat.limit_up_minute is not None, "Should detect limit-up"
    # Bar 5 in our synthetic data = 10:00 = 30 minutes from 9:30
    assert feat.limit_up_minute == 30, f"First limit at 10:00 (30min), got {feat.limit_up_minute}"
    assert feat.open_count == 1, f"Should open once, got {feat.open_count}"
    assert feat.reseal_time is not None, "Should detect reseal"

    print("[PASS] Limit-up quality test passed\n")


def test_real_data():
    """Test with real 5-minute data"""
    print("=" * 60)
    print("Test 3: Real Data (sh600000)")
    print("=" * 60)

    day_bars = read_day("600000", "sh")
    min5_bars = read_min5("600000", "sh")

    # Pick a recent date
    target_date = date(2026, 4, 15)
    prev_date = date(2026, 4, 14)

    # Get prev close
    prev_close = None
    for b in day_bars:
        if b.dt.date() == prev_date:
            prev_close = b.close
            break

    feat = extract_for_date(min5_bars, target_date, prev_close, is_st=False)

    print(f"Morning thrust:   {feat.morning_thrust:.4f}")
    print(f"Afternoon thrust: {feat.afternoon_thrust:.4f}")
    print(f"Last 30min trend: {feat.last_30min_trend:.4f}")
    print(f"Close to high:    {feat.close_to_high:.4f}")
    print(f"Pressure ratio:   {feat.pressure_ratio:.4f}")
    print(f"VWAP position:    {feat.vwap_position:.4f}")
    print(f"Morning vol:      {feat.morning_vol:.4f}%")
    print(f"Afternoon vol:    {feat.afternoon_vol:.4f}%")
    print(f"Limit-up minute:  {feat.limit_up_minute}")

    assert feat.morning_thrust != 0, "Should have morning thrust"
    assert 0 < feat.close_to_high <= 1.0, "Close to high should be in (0,1]"

    print("[PASS] Real data test passed\n")


def test_vwap_bounces():
    """Test VWAP bounce counting"""
    print("=" * 60)
    print("Test 4: VWAP Bounce Counting")
    print("=" * 60)

    base = datetime(2024, 6, 11, 9, 35)
    bars = []
    for i in range(48):
        hour = 9 + (i * 5 + 35) // 60
        minute = (i * 5 + 35) % 60
        if i >= 24:
            j = i - 24
            hour = 13 + (j * 5 + 5) // 60
            minute = (j * 5 + 5) % 60
        dt = datetime(2024, 6, 11, hour, minute)

        # Price above VWAP, dips below, recovers = 1 bounce
        if i < 10:
            o, h, l, c = 10.5, 10.6, 10.4, 10.5
        elif i < 15:
            o, h, l, c = 10.4, 10.4, 10.0, 10.0  # Dip below
        elif i < 20:
            o, h, l, c = 10.1, 10.5, 10.1, 10.5  # Recover
        elif i < 25:
            o, h, l, c = 10.5, 10.5, 10.2, 10.2  # Dip below again
        elif i < 30:
            o, h, l, c = 10.3, 10.6, 10.3, 10.6  # Recover again
        else:
            o, h, l, c = 10.5, 10.5, 10.5, 10.5

        bars.append(make_bar(dt, o, h, l, c))

    extractor = MicrostructureExtractor()
    feat = extractor.extract(bars, prev_close=10.0, is_st=False)

    print(f"VWAP bounces: {feat.vwap_bounce_count}")
    # Should detect at least 1-2 bounces
    assert feat.vwap_bounce_count >= 1, "Should detect VWAP bounces"

    print("[PASS] VWAP bounce test passed\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Microstructure Feature Test Suite")
    print("=" * 60 + "\n")

    try:
        test_basic_features()
        test_limit_up_quality()
        test_real_data()
        test_vwap_bounces()

        print("=" * 60)
        print("[SUCCESS] All microstructure tests passed!")
        print("=" * 60)

    except Exception as e:
        print("\n[FAIL] Test failed: %s" % e)
        import traceback
        traceback.print_exc()
        sys.exit(1)
