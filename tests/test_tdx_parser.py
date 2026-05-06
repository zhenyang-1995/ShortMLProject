"""
Tongdaxin Data Parser Test Suite
Validate data correctness: prices, volume, datetime
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from data.tdx_parser import TDXParser, read_day, read_min5, to_15min, to_30min, to_60min


def test_day_parser():
    """Test daily bar parsing"""
    print("=" * 60)
    print("Test 1: Daily Bar Parser (sh600000 PuFa Bank)")
    print("=" * 60)

    parser = TDXParser()
    bars = parser.read_day_bars("600000", "sh")

    print("Total records: %d" % len(bars))
    print("First: %s" % bars[0])
    print("Last: %s" % bars[-1])
    print("Middle: %s" % bars[len(bars)//2])

    # Basic checks
    assert len(bars) > 0, "Daily data is empty"
    assert bars[0].open > 0, "Open price invalid"
    assert bars[0].high >= bars[0].low, "High < Low"
    assert bars[0].amount >= 0, "Amount negative"
    assert bars[0].vol >= 0, "Volume negative"

    # Check date continuity (gaps = holidays/weekends)
    from datetime import timedelta
    gaps = []
    for i in range(1, min(30, len(bars))):
        gap = (bars[i].dt - bars[i-1].dt).days
        if gap > 3:
            gaps.append((bars[i-1].dt.strftime('%Y-%m-%d'), bars[i].dt.strftime('%Y-%m-%d'), gap))
    if gaps:
        print("  Found %d large gaps (likely holidays)" % len(gaps))
        for g in gaps[:5]:
            print("    %s -> %s = %d days" % g)

    print("[PASS] Daily parser test passed\n")
    return bars


def test_min5_parser():
    """Test 5-min bar parsing"""
    print("=" * 60)
    print("Test 2: 5-Min Bar Parser (sh600000 PuFa Bank)")
    print("=" * 60)

    bars = read_min5("600000", "sh")

    print("Total records: %d" % len(bars))
    print("First: %s" % bars[0])
    print("Second: %s" % bars[1])
    print("Record 49 (2nd day 1st bar): %s" % bars[48])
    print("Last: %s" % bars[-1])

    # Basic checks
    assert len(bars) > 0, "5-min data is empty"
    assert len(bars) % 48 == 0, "Record count not multiple of 48"
    assert bars[0].open > 0, "Open price invalid"

    # Time check: 48 bars per day
    n_days = len(bars) // 48
    print("Trading days: %d" % n_days)

    # Check day 1 bar times
    day1 = bars[:48]
    print("\nDay 1 (%s) bar times:" % day1[0].dt.strftime('%Y-%m-%d'))
    for b in day1[:5]:
        print("  %s O=%.2f C=%.2f" % (b.dt.strftime('%H:%M'), b.open, b.close))
    print("  ...")
    for b in day1[-3:]:
        print("  %s O=%.2f C=%.2f" % (b.dt.strftime('%H:%M'), b.open, b.close))

    # First bar should be 9:35
    assert day1[0].dt.hour == 9 and day1[0].dt.minute == 35, \
        "First bar time wrong: %s" % day1[0].dt.strftime('%H:%M')

    # Morning last should be 11:30
    morning_last = [b for b in day1 if b.dt.hour < 13][-1]
    assert morning_last.dt.hour == 11 and morning_last.dt.minute == 30, \
        "Morning last time wrong: %s" % morning_last.dt.strftime('%H:%M')

    # Afternoon first should be 13:05
    afternoon_first = [b for b in day1 if b.dt.hour >= 13][0]
    assert afternoon_first.dt.hour == 13 and afternoon_first.dt.minute == 5, \
        "Afternoon first time wrong: %s" % afternoon_first.dt.strftime('%H:%M')

    # Last bar should be 15:00
    assert day1[-1].dt.hour == 15 and day1[-1].dt.minute == 0, \
        "Last bar time wrong: %s" % day1[-1].dt.strftime('%H:%M')

    print("[PASS] 5-min parser test passed\n")
    return bars


def test_kline_resample(min5_bars):
    """Test K-line resampling"""
    print("=" * 60)
    print("Test 3: K-line Resampling")
    print("=" * 60)

    # Use day 1's 48 bars
    day1_5min = min5_bars[:48]

    day1_15min = to_15min(day1_5min)
    day1_30min = to_30min(day1_5min)
    day1_60min = to_60min(day1_5min)

    print("5-min bars:  %d" % len(day1_5min))
    print("15-min bars: %d (expected: %d)" % (len(day1_15min), 48//3))
    print("30-min bars: %d (expected: %d)" % (len(day1_30min), 48//6))
    print("60-min bars: %d (expected: %d)" % (len(day1_60min), 48//12))

    assert len(day1_15min) == 16, "15-min count wrong"
    assert len(day1_30min) == 8, "30-min count wrong"
    assert len(day1_60min) == 4, "60-min count wrong"

    # Verify resample logic
    first_3 = day1_5min[:3]
    synth_15 = day1_15min[0]
    assert synth_15.open == first_3[0].open, "15-min open wrong"
    assert synth_15.close == first_3[-1].close, "15-min close wrong"
    assert synth_15.high == max(b.high for b in first_3), "15-min high wrong"
    assert synth_15.low == min(b.low for b in first_3), "15-min low wrong"
    assert abs(synth_15.amount - sum(b.amount for b in first_3)) < 0.01, "15-min amount wrong"

    print("\nDay 1 - 15-min bars:")
    for b in day1_15min:
        print("  %s O=%.2f H=%.2f L=%.2f C=%.2f" % (
            b.dt.strftime('%H:%M'), b.open, b.high, b.low, b.close))

    print("[PASS] K-line resample test passed\n")


def test_price_consistency(day_bars, min5_bars):
    """Test daily vs 5-min price consistency"""
    print("=" * 60)
    print("Test 4: Daily vs 5-min Price Consistency")
    print("=" * 60)

    from collections import defaultdict
    daily_from_min5 = defaultdict(lambda: {"o": None, "h": -1e9, "l": 1e9, "c": None, "a": 0, "v": 0})

    for b in min5_bars:
        d = b.dt.date()
        rec = daily_from_min5[d]
        if rec["o"] is None:
            rec["o"] = b.open
        rec["h"] = max(rec["h"], b.high)
        rec["l"] = min(rec["l"], b.low)
        rec["c"] = b.close
        rec["a"] += b.amount
        rec["v"] += b.vol

    day_map = {b.dt.date(): b for b in day_bars}
    overlap_dates = sorted(set(daily_from_min5.keys()) & set(day_map.keys()))
    print("Overlapping trading days: %d" % len(overlap_dates))

    mismatches = 0
    for d in overlap_dates:
        m = daily_from_min5[d]
        db = day_map[d]
        ok = (
            abs(m["o"] - db.open) < 0.015 and
            abs(m["h"] - db.high) < 0.015 and
            abs(m["l"] - db.low) < 0.015 and
            abs(m["c"] - db.close) < 0.015 and
            abs(m["a"] - db.amount) / max(db.amount, 1) < 0.02 and
            abs(m["v"] - db.vol) / max(db.vol, 1) < 0.02
        )
        if not ok:
            mismatches += 1
            if mismatches <= 3:
                print("  Mismatch on %s:" % d)
                print("    5min->day: O=%.2f H=%.2f L=%.2f C=%.2f A=%.0f V=%d" % (
                    m["o"], m["h"], m["l"], m["c"], m["a"], m["v"]))
                print("    .day:      O=%.2f H=%.2f L=%.2f C=%.2f A=%.0f V=%d" % (
                    db.open, db.high, db.low, db.close, db.amount, db.vol))

    print("Mismatches: %d / %d" % (mismatches, len(overlap_dates)))
    assert mismatches == 0, "%d daily vs 5-min mismatches found!" % mismatches
    print("[PASS] Daily vs 5-min consistency verified for all %d days\n" % len(overlap_dates))


def test_index_data():
    """Test index data (Shanghai Composite)"""
    print("=" * 60)
    print("Test 5: Index Data Parser (sh000001 SSE Composite)")
    print("=" * 60)

    min5 = read_min5("000001", "sh")
    print("5-min records: %d" % len(min5))
    print("First: %s" % min5[0])
    print("Last day first: %s" % min5[-48])
    print("Last day last: %s" % min5[-1])

    assert len(min5) > 0, "Index data empty"
    assert min5[0].open > 2000, "SSE open abnormal (should >2000)"
    assert min5[0].open < 5000, "SSE open abnormal (should <5000)"

    print("[PASS] Index data test passed\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Tongdaxin Data Parser Test Suite")
    print("=" * 60 + "\n")

    try:
        day_bars = test_day_parser()
        min5_bars = test_min5_parser()
        test_kline_resample(min5_bars)
        test_price_consistency(day_bars, min5_bars)
        test_index_data()

        print("=" * 60)
        print("[SUCCESS] All tests passed! Parser works correctly.")
        print("=" * 60)

    except Exception as e:
        print("\n[FAIL] Test failed: %s" % e)
        import traceback
        traceback.print_exc()
        sys.exit(1)
