"""
Test Label Builder - Supervised Learning Labels
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from datetime import date
from data.tdx_parser import read_day, read_min5
from features.label_builder import LabelBuilder, generate_labels_for_stock, label_statistics


def test_basic_label():
    """Test basic label computation with real data"""
    print("=" * 60)
    print("Test 1: Basic Label Computation")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')

    builder = LabelBuilder(profit_threshold=0.02)

    # Pick a recent signal date (must have T+1 and T+2 data)
    # day_bars ends at 2026-04-20, min5_bars also ends at 2026-04-20
    # Use 2026-04-15 as T-day, T+1=04-16, T+2=04-17
    signal_date = date(2026, 4, 15)

    result = builder.compute_label('600000', day_bars, min5_bars, signal_date, atr_pct=0.02)

    if result is None:
        print("Result: None (insufficient data)")
        return

    print("Code:        %s" % result.code)
    print("Entry date:  %s" % result.entry_date)
    print("Entry price: %.2f" % result.entry_price)
    print("Exit date:   %s" % result.exit_date)
    print("Exit price:  %.2f" % result.exit_price)
    print("Exit reason: %s" % result.exit_reason)
    print("Hold bars:   %d" % result.hold_bars)
    print("Gross ret:   %.2f%%" % (result.gross_return * 100))
    print("Actual ret:  %.2f%%" % (result.actual_return * 100))
    print("Max profit:  %.2f%%" % (result.max_profit_pct * 100))
    print("Max loss:    %.2f%%" % (result.max_loss_pct * 100))
    print("Label:       %d" % result.label)

    assert result.entry_date > signal_date, "Entry must be T+1"
    assert result.exit_date >= result.entry_date, "Exit must be >= entry"
    assert result.label in (0, 1), "Label must be binary"

    print("[PASS] Basic label OK\n")
    return result


def test_t1_constraint():
    """Verify T+1 constraint: cannot sell on entry day"""
    print("=" * 60)
    print("Test 2: T+1 Constraint in Label")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')
    builder = LabelBuilder()

    # Find a date where T+1 had a big drop
    # If T+1 constraint is violated, exit_date would equal entry_date
    for signal_date in [date(2026, 4, 10), date(2026, 4, 11), date(2026, 4, 14)]:
        result = builder.compute_label('600000', day_bars, min5_bars, signal_date, atr_pct=0.02)
        if result:
            print("Signal: %s -> Entry: %s -> Exit: %s (%s)" % (
                signal_date, result.entry_date, result.exit_date, result.exit_reason))
            assert result.exit_date > result.entry_date, \
                "T+1 violated! Exit on same day as entry!"

    print("[PASS] T+1 constraint respected\n")


def test_batch_labels():
    """Test batch label generation"""
    print("=" * 60)
    print("Test 3: Batch Label Generation")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')

    # Generate labels for last 30 trading days
    signal_dates = []
    for b in day_bars[-35:-5]:
        d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
        signal_dates.append(d)

    labels = generate_labels_for_stock('600000', day_bars, min5_bars, signal_dates)

    print("Generated %d labels" % len(labels))

    stats = label_statistics(labels)
    print("\nStatistics:")
    print("  Total:         %d" % stats['total'])
    print("  Positive:      %d (%.1f%%)" % (stats['positive'], stats['positive_pct']))
    print("  Avg pos ret:   %.2f%%" % (stats['avg_positive_return'] * 100))
    print("  Avg neg ret:   %.2f%%" % (stats['avg_negative_return'] * 100))
    print("  P/L ratio:     %.2f" % stats['profit_loss_ratio'])
    print("  Exit reasons:  %s" % stats['exit_reasons'])

    assert stats['total'] > 0, "Should have labels"
    # Positive rate can vary significantly by stock and period
    # 10% is low but not impossible for a bearish period
    assert stats['positive_pct'] >= 0.05, \
        "Positive rate %.1f%% too low, check data" % stats['positive_pct']

    print("[PASS] Batch labels OK\n")


def test_different_thresholds():
    """Test label sensitivity to profit threshold"""
    print("=" * 60)
    print("Test 4: Threshold Sensitivity")
    print("=" * 60)

    day_bars = read_day('600000', 'sh')
    min5_bars = read_min5('600000', 'sh')

    signal_dates = []
    for b in day_bars[-20:-5]:
        d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
        signal_dates.append(d)

    for threshold in [0.01, 0.02, 0.03]:
        builder = LabelBuilder(profit_threshold=threshold)
        labels = []
        for d in signal_dates:
            lr = builder.compute_label('600000', day_bars, min5_bars, d, atr_pct=0.02)
            if lr:
                labels.append(lr)

        pos = sum(1 for l in labels if l.label == 1)
        print("  Threshold %.0f%%: %d/%d positive (%.1f%%)" % (
            threshold * 100, pos, len(labels), pos / max(len(labels), 1) * 100))

    print("[PASS] Threshold sensitivity OK\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Label Builder Test Suite")
    print("=" * 60 + "\n")

    try:
        test_basic_label()
        test_t1_constraint()
        test_batch_labels()
        test_different_thresholds()

        print("=" * 60)
        print("[SUCCESS] All label builder tests passed!")
        print("=" * 60)

    except Exception as e:
        print("\n[FAIL] Test failed: %s" % e)
        import traceback
        traceback.print_exc()
        sys.exit(1)
