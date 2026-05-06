"""
Backtest Engine Test Suite
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from datetime import date, timedelta
from dataclasses import dataclass

from backtest.engine import BacktestEngine, Signal, Trade
from backtest.report import ReportGenerator


@dataclass
class MockBar:
    """Mock bar for testing"""
    dt: date
    open: float
    high: float
    low: float
    close: float
    amount: float = 0
    vol: int = 0
    
    @property
    def date(self):
        return self.dt


def create_mock_bars(code: str, start_date: date, num_days: int,
                     base_price: float = 10.0) -> list:
    """Create mock daily bars for testing"""
    bars = []
    price = base_price
    for i in range(num_days):
        d = start_date + timedelta(days=i)
        # Skip weekends
        if d.weekday() >= 5:
            continue
        
        change = 0.02 if i % 5 != 0 else -0.03  # Most days up, every 5th day down
        price = price * (1 + change)
        
        bars.append(MockBar(
            dt=d,
            open=price * 0.99,
            high=price * 1.02,
            low=price * 0.98,
            close=price,
            amount=100_000_000,
            vol=1_000_000
        ))
    return bars


def test_basic_backtest():
    """Test basic buy and sell"""
    print("=" * 60)
    print("Test 1: Basic Buy/Sell")
    print("=" * 60)
    
    engine = BacktestEngine(initial_capital=1_000_000)
    
    # Create mock data
    start_date = date(2024, 1, 2)
    all_bars = {
        '600000': create_mock_bars('600000', start_date, 20),
    }
    
    # Create signal for day 5
    day5 = all_bars['600000'][4].dt
    signals = [
        Signal(
            code='600000',
            date=all_bars['600000'][3].dt,  # T日
            buy_date=day5,  # T+1日
            score=80,
            buy_zone=(-0.05, 0.10),
            stop_loss=-0.04,
            take_profit=0.06,
            hold_time=8,
            confidence=0.7,
            atr_pct=0.02
        )
    ]
    
    result = engine.run(signals, all_bars)
    
    print(f"Initial: {result.initial_capital:,.0f}")
    print(f"Final:   {result.final_assets:,.0f}")
    print(f"Trades:  {len(result.trades)}")
    
    for t in result.trades:
        print(f"  {t.action} {t.code} @ {t.price:.2f} x {t.shares} ({t.date})")
    
    assert len([t for t in result.trades if t.action == 'BUY']) == 1, "Should have 1 buy"
    assert len([t for t in result.trades if t.action == 'SELL']) >= 0, "May have sell"
    
    print("[PASS] Basic backtest\n")
    return result


def test_t1_constraint():
    """Test T+1 constraint: cannot sell on same day"""
    print("=" * 60)
    print("Test 2: T+1 Constraint")
    print("=" * 60)
    
    engine = BacktestEngine(initial_capital=1_000_000)
    
    start_date = date(2024, 1, 2)
    all_bars = {
        '600000': create_mock_bars('600000', start_date, 10),
    }
    
    # Buy on day 3
    day3 = all_bars['600000'][2].dt
    signals = [
        Signal(
            code='600000',
            date=all_bars['600000'][1].dt,
            buy_date=day3,
            score=80,
            buy_zone=(-0.05, 0.10),
            stop_loss=-0.10,  # Very loose to avoid immediate stop
            take_profit=0.20,  # Very high to avoid immediate profit
            hold_time=8,
            confidence=0.7,
            atr_pct=0.02
        )
    ]
    
    result = engine.run(signals, all_bars)
    
    # Check positions after buy
    buy_trade = [t for t in result.trades if t.action == 'BUY'][0]
    sell_trades = [t for t in result.trades if t.action == 'SELL']
    
    print(f"Buy date: {buy_trade.date}")
    print(f"Sell trades: {len(sell_trades)}")
    
    for t in sell_trades:
        print(f"  SELL on {t.date}")
        # Sell date must be > buy date
        assert t.date > buy_trade.date, "T+1 violated!"
    
    print("[PASS] T+1 constraint\n")


def test_cash_limit():
    """Test cash limit: cannot buy more than available cash"""
    print("=" * 60)
    print("Test 3: Cash Limit")
    print("=" * 60)
    
    engine = BacktestEngine(initial_capital=100_000)
    
    start_date = date(2024, 1, 2)
    all_bars = {
        '600000': create_mock_bars('600000', start_date, 15, base_price=100.0),
        '600001': create_mock_bars('600001', start_date, 15, base_price=100.0),
        '600002': create_mock_bars('600002', start_date, 15, base_price=100.0),
        '600003': create_mock_bars('600003', start_date, 15, base_price=100.0),
    }
    
    # 4 signals on same day
    day3 = all_bars['600000'][2].dt
    signals = [
        Signal('600000', all_bars['600000'][1].dt, day3, 90, (-0.05, 0.10), -0.04, 0.06, 8, 0.8, 0.02),
        Signal('600001', all_bars['600001'][1].dt, day3, 85, (-0.05, 0.10), -0.04, 0.06, 8, 0.8, 0.02),
        Signal('600002', all_bars['600002'][1].dt, day3, 80, (-0.05, 0.10), -0.04, 0.06, 8, 0.8, 0.02),
        Signal('600003', all_bars['600003'][1].dt, day3, 75, (-0.05, 0.10), -0.04, 0.06, 8, 0.8, 0.02),
    ]
    
    result = engine.run(signals, all_bars)
    
    buy_trades = [t for t in result.trades if t.action == 'BUY']
    print(f"Capital: {result.initial_capital:,.0f}")
    print(f"Buy trades: {len(buy_trades)}")
    
    # Should not buy more than 3 (MAX_DAILY_BUYS) and not exceed cash
    assert len(buy_trades) <= 3, f"Bought {len(buy_trades)} stocks, max is 3"
    
    total_cost = sum(t.amount + t.costs for t in buy_trades)
    print(f"Total cost: {total_cost:,.0f}")
    assert total_cost <= result.initial_capital, "Exceeded cash!"
    
    print("[PASS] Cash limit\n")


def test_costs():
    """Test transaction costs"""
    print("=" * 60)
    print("Test 4: Transaction Costs")
    print("=" * 60)
    
    engine = BacktestEngine(initial_capital=1_000_000)
    
    start_date = date(2024, 1, 2)
    all_bars = {
        '600000': create_mock_bars('600000', start_date, 15),
    }
    
    day3 = all_bars['600000'][2].dt
    signals = [
        Signal('600000', all_bars['600000'][1].dt, day3, 80, (-0.05, 0.10), -0.10, 0.20, 8, 0.7, 0.02),
    ]
    
    result = engine.run(signals, all_bars)
    
    buy = [t for t in result.trades if t.action == 'BUY'][0]
    
    # Buy cost = commission only (0.03%)
    expected_commission = buy.amount * 0.0003
    print(f"Buy amount: {buy.amount:,.0f}")
    print(f"Buy costs:  {buy.costs:,.0f}")
    print(f"Expected commission: {expected_commission:,.0f}")
    
    assert abs(buy.costs - expected_commission) < 1, "Buy cost mismatch"
    
    sells = [t for t in result.trades if t.action == 'SELL']
    if sells:
        sell = sells[0]
        # Sell cost = commission (0.03%) + stamp tax (0.1%)
        expected_sell_cost = sell.amount * (0.0003 + 0.001)
        print(f"Sell amount: {sell.amount:,.0f}")
        print(f"Sell costs:  {sell.costs:,.0f}")
        print(f"Expected sell cost: {expected_sell_cost:,.0f}")
        assert abs(sell.costs - expected_sell_cost) < 1, "Sell cost mismatch"
    
    print("[PASS] Transaction costs\n")


def test_report():
    """Test report generation"""
    print("=" * 60)
    print("Test 5: Report Generation")
    print("=" * 60)
    
    result = test_basic_backtest()
    ReportGenerator.print_report(result)
    
    metrics = ReportGenerator.generate(result)
    assert 'total_return' in metrics
    assert 'max_drawdown' in metrics
    
    print("[PASS] Report generation\n")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Backtest Engine Test Suite")
    print("=" * 60 + "\n")
    
    try:
        test_basic_backtest()
        test_t1_constraint()
        test_cash_limit()
        test_costs()
        test_report()
        
        print("=" * 60)
        print("[SUCCESS] All backtest tests passed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n[FAIL] Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
