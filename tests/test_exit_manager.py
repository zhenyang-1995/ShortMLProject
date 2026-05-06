"""
Test Multi-Layer Exit Manager
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from datetime import datetime
from data.tdx_parser import Bar
from backtest.exit_manager import ExitManager


def make_bar(dt, o, h, l, c, vol=100000, amt=1000000):
    return Bar(dt=dt, open=o, high=h, low=l, close=c, amount=amt, vol=vol)


def test_stop_loss():
    """Test hard stop loss trigger"""
    print("=" * 60)
    print("Test 1: Hard Stop Loss")
    print("=" * 60)

    entry = 10.0
    stop_price = entry * 0.96  # -4%

    # Bar 3 low hits stop (stop = 9.6)
    bars = [
        make_bar(datetime(2024,6,11,9,35), 10.0, 10.1, 9.95, 10.05),
        make_bar(datetime(2024,6,11,9,40), 10.05, 10.08, 10.0, 10.02),
        make_bar(datetime(2024,6,11,9,45), 10.02, 10.03, 9.50, 9.55),  # Hits stop
        make_bar(datetime(2024,6,11,9,50), 9.55, 9.60, 9.40, 9.45),
    ]

    mgr = ExitManager(stop_loss_pct=-0.04, use_atr=False)
    result = mgr.check_exit(entry, bars, atr_pct=0.02)

    print(f"Exited: {result.exited}")
    print(f"Reason: {result.reason}")
    print(f"Price:  {result.exit_price:.2f}")
    print(f"Bar:    {result.exit_bar_idx}")

    assert result.exited, "Should trigger stop loss"
    assert result.reason == 'STOP_LOSS', f"Wrong reason: {result.reason}"
    assert result.exit_bar_idx == 2, f"Wrong bar: {result.exit_bar_idx}"

    print("[PASS] Stop loss test passed\n")


def test_take_profit():
    """Test fixed take profit trigger"""
    print("=" * 60)
    print("Test 2: Fixed Take Profit")
    print("=" * 60)

    entry = 10.0
    profit_price = entry * 1.06  # +6%

    bars = [
        make_bar(datetime(2024,6,11,9,35), 10.0, 10.2, 9.95, 10.15),
        make_bar(datetime(2024,6,11,9,40), 10.15, 10.7, 10.1, 10.4),  # Hits profit 10.6
        make_bar(datetime(2024,6,11,9,45), 10.4, 10.5, 10.3, 10.35),
    ]

    mgr = ExitManager(
        take_profit_pct=0.06,
        trailing_trigger_pct=0.20,  # Disable trailing to test take-profit alone
        use_atr=False
    )
    result = mgr.check_exit(entry, bars, atr_pct=0.02)

    print(f"Exited: {result.exited}")
    print(f"Reason: {result.reason}")
    print(f"Price:  {result.exit_price:.2f}")

    assert result.exited, "Should trigger take profit"
    assert result.reason == 'TAKE_PROFIT', f"Wrong reason: {result.reason}"

    print("[PASS] Take profit test passed\n")


def test_trailing_stop():
    """Test trailing stop trigger"""
    print("=" * 60)
    print("Test 3: Trailing Stop")
    print("=" * 60)

    entry = 10.0
    # trailing_trigger = +3%, trailing_retain = 50%
    # If price reaches 10.50 (+5%), trailing stop = 10.0 + (0.50 * 0.5) = 10.25

    bars = [
        make_bar(datetime(2024,6,11,9,35), 10.0, 10.2, 10.0, 10.15),
        make_bar(datetime(2024,6,11,9,40), 10.15, 10.5, 10.1, 10.5),   # Activate trailing
        make_bar(datetime(2024,6,11,9,45), 10.5, 10.6, 10.4, 10.55),  # Higher
        make_bar(datetime(2024,6,11,9,50), 10.55, 10.55, 10.2, 10.25), # Hit trailing stop
    ]

    mgr = ExitManager(
        trailing_trigger_pct=0.03,
        trailing_retain_ratio=0.50,
        use_atr=False
    )
    result = mgr.check_exit(entry, bars, atr_pct=0.02)

    print(f"Exited: {result.exited}")
    print(f"Reason: {result.reason}")
    print(f"Price:  {result.exit_price:.2f}")
    print(f"Max P&L: {result.max_profit_pct:.2%}")

    assert result.exited, "Should trigger trailing stop"
    assert result.reason == 'TRAILING_STOP', f"Wrong reason: {result.reason}"
    # Trailing stop should be >= 10.25 (entry + 50% of max profit ~10.55)
    assert result.exit_price >= 10.25, f"Trailing stop too low: {result.exit_price}"

    print("[PASS] Trailing stop test passed\n")


def test_priority():
    """Test exit priority: stop loss > take profit > trailing stop"""
    print("=" * 60)
    print("Test 4: Exit Priority")
    print("=" * 60)

    entry = 10.0
    # In same bar: low hits stop AND high hits profit
    # Stop loss should win (higher priority)

    bars = [
        make_bar(datetime(2024,6,11,9,35), 10.0, 10.7, 9.5, 10.3),
        # Both stop (9.5 < 9.6) and profit (10.7 > 10.6) triggered
    ]

    mgr = ExitManager(
        stop_loss_pct=-0.04,
        take_profit_pct=0.06,
        use_atr=False
    )
    result = mgr.check_exit(entry, bars, atr_pct=0.02)

    print(f"Exited: {result.exited}")
    print(f"Reason: {result.reason}")

    assert result.reason == 'STOP_LOSS', "Stop loss should have priority"

    print("[PASS] Priority test passed\n")


def test_dynamic_atr():
    """Test dynamic parameter computation based on ATR"""
    print("=" * 60)
    print("Test 5: Dynamic ATR-Based Parameters")
    print("=" * 60)

    mgr = ExitManager(use_atr=True)

    # High volatility stock: ATR=5%
    params_high = mgr.compute_params(atr_pct=0.05)
    print(f"High vol (ATR=5%): stop={params_high['stop_loss']:.2%}, profit={params_high['take_profit']:.2%}")

    # Low volatility stock: ATR=2%
    params_low = mgr.compute_params(atr_pct=0.02)
    print(f"Low vol (ATR=2%):  stop={params_low['stop_loss']:.2%}, profit={params_low['take_profit']:.2%}")

    assert params_high['stop_loss'] < params_low['stop_loss'], "High vol should have wider stop"
    assert params_high['take_profit'] > params_low['take_profit'], "High vol should have wider profit"

    print("[PASS] Dynamic ATR test passed\n")


def test_time_exit():
    """Test time-based exit"""
    print("=" * 60)
    print("Test 6: Time Exit")
    print("=" * 60)

    entry = 10.0
    # Build 48 bars with correct time calculation
    from datetime import timedelta
    base = datetime(2024,6,11,9,35)
    bars = []
    for i in range(48):
        # Handle lunch break
        minutes_from_open = i * 5
        if minutes_from_open >= 115:  # After 11:30 (115 min from 9:35)
            minutes_from_open += 90    # Skip 90 min lunch
        t = base + timedelta(minutes=minutes_from_open)
        bars.append(make_bar(t, 10.0, 10.1, 9.95, 10.05))

    mgr = ExitManager(use_atr=False, max_hold_bars=48)
    result = mgr.check_exit(entry, bars, atr_pct=0.02, bars_held=0)

    print(f"Exited: {result.exited}")
    print(f"Reason: {result.reason}")

    # total_bars = 0 + 48 = 48 >= max_hold=48 -> exit
    assert result.exited, "Should trigger time exit"
    assert result.reason == 'TIME_EXIT', f"Wrong reason: {result.reason}"

    print("[PASS] Time exit test passed\n")


def test_no_exit():
    """Test when no exit conditions are met"""
    print("=" * 60)
    print("Test 7: No Exit")
    print("=" * 60)

    entry = 10.0
    # Price stays within -2% to +3% range
    bars = [
        make_bar(datetime(2024,6,11,9,35), 10.0, 10.2, 9.9, 10.1),
        make_bar(datetime(2024,6,11,9,40), 10.1, 10.25, 10.0, 10.15),
        make_bar(datetime(2024,6,11,9,45), 10.15, 10.2, 10.05, 10.1),
    ]

    mgr = ExitManager(
        stop_loss_pct=-0.04,
        take_profit_pct=0.06,
        use_atr=False,
        max_hold_bars=100
    )
    result = mgr.check_exit(entry, bars, atr_pct=0.02)

    print(f"Exited: {result.exited}")
    print(f"Reason: '{result.reason}'")

    assert not result.exited, "Should not exit"
    assert result.reason == '', "Reason should be empty"

    print("[PASS] No exit test passed\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Exit Manager Test Suite")
    print("=" * 60 + "\n")

    try:
        test_stop_loss()
        test_take_profit()
        test_trailing_stop()
        test_priority()
        test_dynamic_atr()
        test_time_exit()
        test_no_exit()

        print("=" * 60)
        print("[SUCCESS] All exit manager tests passed!")
        print("=" * 60)

    except Exception as e:
        print("\n[FAIL] Test failed: %s" % e)
        import traceback
        traceback.print_exc()
        sys.exit(1)
