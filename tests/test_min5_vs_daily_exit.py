"""
Compare daily-bar exit vs 5-minute-bar exit

Scenario: A stock gaps down intra-day, triggers stop on 5-min but not on daily.
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from datetime import date, datetime, timedelta
from dataclasses import dataclass

from backtest.engine import BacktestEngine, Signal
from backtest.report import ReportGenerator


@dataclass
class MockDayBar:
    dt: date
    open: float
    high: float
    low: float
    close: float
    amount: float = 0
    vol: int = 0


@dataclass
class MockMin5Bar:
    dt: datetime
    open: float
    high: float
    low: float
    close: float
    amount: float = 0
    vol: int = 0


def create_scenario():
    """
    Create a scenario where 5-min exit differs from daily exit.
    T+1 rule applies: buy on T+1, can sell on T+2 earliest.

    Day 1 (T):   signal generated, close = 10.0
    Day 2 (T+1): buy at open = 10.0
                 daily: O=10.0, H=10.2, L=9.8, C=10.1  (holds above stop)
                 5-min: normal
    Day 3 (T+2): intra-day crash then recovers
                 daily: O=10.0, H=10.1, L=9.7, C=10.0
                        -> low=9.7 > stop=9.6, NO daily stop
                 5-min: bar1 O=10.0, H=10.1, L=9.5, C=9.6  -> low=9.5 <= 9.6 STOP
                        bar2 O=9.6, H=9.9, L=9.7, C=10.0   (recovery)
    """
    d1 = date(2024, 1, 3)
    d2 = date(2024, 1, 4)
    d3 = date(2024, 1, 5)

    day_bars = {
        'TEST': [
            MockDayBar(d1, 9.8, 10.2, 9.7, 10.0),   # T-day
            MockDayBar(d2, 10.0, 10.2, 9.8, 10.1),  # T+1: buy day
            MockDayBar(d3, 10.0, 10.1, 9.7, 10.0),  # T+2: crash & recover, low=9.7 > 9.6
        ]
    }

    min5_bars = {
        'TEST': [
            # Day 1 (T) - minimal
            MockMin5Bar(datetime(2024, 1, 3, 9, 35), 9.8, 10.0, 9.7, 10.0),
            # Day 2 (T+1) - normal
            MockMin5Bar(datetime(2024, 1, 4, 9, 35), 10.0, 10.15, 9.95, 10.1),
            # Day 3 (T+2) - intra-day crash & recover
            MockMin5Bar(datetime(2024, 1, 5, 9, 35), 10.0, 10.1, 9.5, 9.6),   # CRASH: low=9.5 < 9.6
            MockMin5Bar(datetime(2024, 1, 5, 9, 40), 9.6, 9.9, 9.7, 10.0),    # recovery
        ]
    }

    # atr_pct tuned so that -1.5 * atr = -0.04 (stop_loss)
    # 1.5 * atr = 0.04 -> atr = 0.02667
    signal = Signal(
        code='TEST',
        date=d1,           # T-day
        buy_date=d2,       # T+1
        score=80,
        buy_zone=(-0.05, 0.10),
        stop_loss=-0.04,
        take_profit=0.06,
        hold_time=8,
        confidence=0.7,
        atr_pct=0.02667
    )

    return day_bars, min5_bars, [signal]


def run_comparison():
    print("=" * 60)
    print("Min5 vs Daily Exit Comparison")
    print("=" * 60)

    day_bars, min5_bars, signals = create_scenario()

    print("\nScenario:")
    print("  Entry price: ~10.01 (with slippage)")
    print("  Stop loss:   ~9.61 (-4% via ATR dynamic)")
    print("  Daily T+2:   O=10.0, H=10.1, L=9.7, C=10.0")
    print("               -> Daily low=9.7 > 9.61, NO stop on daily bar")
    print("  5-min T+2:   bar1 low=9.5 <= 9.61, STOP triggered intra-day")
    print()

    # --- Run 1: Daily bar exit (no min5 data) ---
    engine_daily = BacktestEngine(initial_capital=1_000_000, use_min5_exit=False)
    result_daily = engine_daily.run(signals, day_bars)

    print("--- Daily-Bar Exit ---")
    print(f"Final assets: {result_daily.final_assets:,.0f}")
    print(f"Trades: {len(result_daily.trades)}")
    for t in result_daily.trades:
        print(f"  {t.action} {t.code} @ {t.price:.2f} on {t.date} {t.reason}")

    # --- Run 2: 5-min bar exit ---
    engine_min5 = BacktestEngine(initial_capital=1_000_000, use_min5_exit=True)
    result_min5 = engine_min5.run(signals, day_bars, all_min5_bars=min5_bars)

    print("\n--- 5-Min-Bar Exit ---")
    print(f"Final assets: {result_min5.final_assets:,.0f}")
    print(f"Trades: {len(result_min5.trades)}")
    for t in result_min5.trades:
        print(f"  {t.action} {t.code} @ {t.price:.2f} on {t.date} {t.reason}")

    # --- Compare ---
    print("\n--- Comparison ---")
    daily_sell = [t for t in result_daily.trades if t.action == 'SELL']
    min5_sell = [t for t in result_min5.trades if t.action == 'SELL']

    if daily_sell:
        print(f"Daily exit:  {daily_sell[0].reason} @ {daily_sell[0].price:.2f} on {daily_sell[0].date}")
    else:
        print("Daily exit:  No sell (still holding at end)")

    if min5_sell:
        print(f"5-min exit:  {min5_sell[0].reason} @ {min5_sell[0].price:.2f} on {min5_sell[0].date}")
    else:
        print("5-min exit:  No sell (still holding at end)")

    # Verify the expected difference
    assert len(min5_sell) > 0, "5-min should trigger stop loss"
    assert min5_sell[0].reason == 'STOP_LOSS', f"5-min should be STOP_LOSS, got {min5_sell[0].reason}"
    assert min5_sell[0].price < 9.65, f"5-min stop price too high: {min5_sell[0].price}"

    # Daily version should NOT stop-loss (low=9.7 > stop=9.61)
    # It may time-exit or continue holding depending on hold_time
    assert daily_sell[0].reason != 'STOP_LOSS', "Daily should NOT trigger stop loss"

    print("\n[PASS] 5-min exit correctly triggers intra-day stop loss")
    print("       while daily bar misses it (low=9.7 > stop=9.61)")
    print("\nKey insight:")
    print("  Daily exit: %s @ %.2f (missed intra-day crash)" % (daily_sell[0].reason, daily_sell[0].price))
    print("  5-min exit: STOP_LOSS @ %.2f (caught crash early)" % min5_sell[0].price)
    print("  P&L diff:   daily %.2f%% vs 5-min %.2f%%" % (
        (daily_sell[0].price - 10.01) / 10.01 * 100,
        (min5_sell[0].price - 10.01) / 10.01 * 100
    ))

    return result_daily, result_min5


if __name__ == "__main__":
    try:
        run_comparison()
    except Exception as e:
        print(f"\n[FAIL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
