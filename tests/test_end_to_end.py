"""
Test End-to-End Pipeline
Quick validation with small stock universe and short backtest period.
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

from datetime import date
from pipeline.end_to_end import EndToEndPipeline


def test_pipeline_components():
    """Test individual pipeline components"""
    print("=" * 60)
    print("Test 1: Pipeline Component Integration")
    print("=" * 60)

    pipeline = EndToEndPipeline()

    # 1. Scan stocks
    codes = pipeline.scan_valid_stocks(max_stocks=10)
    print("Scanned %d stocks: %s" % (len(codes), codes[:5]))
    assert len(codes) > 0, "No valid stocks found"

    # 2. Load data
    stock_data = pipeline.load_stock_data(codes[:5], need_min5=False)
    print("Loaded %d stocks" % len(stock_data))
    for code, data in stock_data.items():
        print("  %s: %d day bars" % (code, len(data['day_bars'])))

    # 3. Train ranker
    train_end = date(2024, 6, 1)
    metrics = pipeline.train_ranker(stock_data, train_end_date=train_end)
    print("Training metrics: %s" % metrics)

    print("[PASS] Pipeline components OK\n")
    return pipeline, stock_data


def test_backtest_baseline():
    """Test baseline backtest (no ML)"""
    print("=" * 60)
    print("Test 2: Baseline Backtest")
    print("=" * 60)

    pipeline = EndToEndPipeline()
    codes = pipeline.scan_valid_stocks(max_stocks=50)
    stock_data = pipeline.load_stock_data(codes[:30], need_min5=False)

    # Short backtest period
    test_start = date(2024, 6, 2)
    test_end = date(2024, 8, 30)

    result = pipeline.backtest(
        stock_data, test_start, test_end,
        use_ml=False, use_min5_exit=False, skip_sentiment=True
    )

    print("Initial: %.0f" % result.initial_capital)
    print("Final:   %.0f" % result.final_assets)
    print("Return:  %.2f%%" % (result.total_return() * 100))
    print("Trades:  %d" % len(result.trades))

    assert result.final_assets > 0, "Invalid final assets"

    print("[PASS] Baseline backtest OK\n")
    return result


def test_backtest_ml():
    """Test ML-enhanced backtest"""
    print("=" * 60)
    print("Test 3: ML-Enhanced Backtest")
    print("=" * 60)

    pipeline = EndToEndPipeline()
    codes = pipeline.scan_valid_stocks(max_stocks=50)
    stock_data = pipeline.load_stock_data(codes[:30], need_min5=False)

    # Train
    train_end = date(2024, 6, 1)
    pipeline.train_ranker(stock_data, train_end_date=train_end)

    # Backtest
    test_start = date(2024, 6, 2)
    test_end = date(2024, 8, 30)

    result = pipeline.backtest(
        stock_data, test_start, test_end,
        use_ml=True, use_min5_exit=False, skip_sentiment=True
    )

    print("Initial: %.0f" % result.initial_capital)
    print("Final:   %.0f" % result.final_assets)
    print("Return:  %.2f%%" % (result.total_return() * 100))
    print("Trades:  %d" % len(result.trades))

    print("[PASS] ML backtest OK\n")
    return result


def test_comparison():
    """Test baseline vs ML comparison"""
    print("=" * 60)
    print("Test 4: Baseline vs ML Comparison")
    print("=" * 60)

    pipeline = EndToEndPipeline()
    codes = pipeline.scan_valid_stocks(max_stocks=50)
    stock_data = pipeline.load_stock_data(codes[:30], need_min5=False)

    train_end = date(2024, 6, 1)
    test_start = date(2024, 6, 2)
    test_end = date(2024, 8, 30)

    # Train
    pipeline.train_ranker(stock_data, train_end_date=train_end)

    # Baseline
    baseline = pipeline.backtest(stock_data, test_start, test_end, use_ml=False, skip_sentiment=True)

    # ML
    ml = pipeline.backtest(stock_data, test_start, test_end, use_ml=True, skip_sentiment=True)

    print("\nComparison:")
    print("  Baseline: %.2f%% (%d trades)" % (baseline.total_return() * 100, len(baseline.trades)))
    print("  ML:       %.2f%% (%d trades)" % (ml.total_return() * 100, len(ml.trades)))
    print("  Delta:    %+.2f%%" % ((ml.total_return() - baseline.total_return()) * 100))

    print("[PASS] Comparison OK\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("End-to-End Pipeline Test Suite")
    print("=" * 60 + "\n")

    try:
        test_pipeline_components()
        test_backtest_baseline()
        test_backtest_ml()
        test_comparison()

        print("=" * 60)
        print("[SUCCESS] All end-to-end tests passed!")
        print("=" * 60)

    except Exception as e:
        print("\n[FAIL] Test failed: %s" % e)
        import traceback
        traceback.print_exc()
        sys.exit(1)
