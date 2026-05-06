"""
Walk-Forward Validation

Monthly rolling training and validation:
- Train on past N months
- Predict next month
- Accumulate trades and compute metrics
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

import pickle
import gzip
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

from data.tdx_parser import TDXParser, Bar
from features.stock_filter import StockCodeFilter
from features.candidate_pool import CandidatePoolBuilder
from features.stock_scorer import StockScorer
from features.feature_engine import FeatureEngine
from models.ranker import LightGBMRanker, DatasetBuilder
from backtest.engine import BacktestEngine, Signal
from backtest.report import ReportGenerator


class WalkForwardValidator:
    """Walk-forward validation with monthly rolling windows"""

    def __init__(self, data_root: str = r"D:\tdx\vipdoc",
                 markets: List[str] = None):
        self.parser = TDXParser(data_root)
        self.markets = markets or ["sh"]
        self.filter = StockCodeFilter()
        self.pool_builder = CandidatePoolBuilder()
        self.scorer = StockScorer()
        self.feature_engine = FeatureEngine()
        self.dataset_builder = DatasetBuilder()

    def run(self, stock_codes: List[str],
            stock_markets: Dict[str, str],
            train_months: int = 12,
            test_months: int = 1,
            start_date: date = date(2023, 1, 1),
            end_date: date = date(2026, 4, 20),
            use_min5: bool = False,
            hold_days: int = 5) -> Dict:
        """
        Run walk-forward validation.

        Args:
            stock_codes: List of stock codes to test
            train_months: Training window in months
            test_months: Testing window in months
            start_date: Overall start date
            end_date: Overall end date

        Returns:
            Combined backtest result and metrics
        """
        print("=" * 60)
        print("Walk-Forward Validation")
        print("=" * 60)
        print("Stocks: %d" % len(stock_codes))
        print("Train window: %d months" % train_months)
        print("Test window: %d months" % test_months)
        print("Period: %s to %s" % (start_date, end_date))
        print()

        # Load all data upfront
        stock_data = {}
        for code in stock_codes:
            market = stock_markets.get(code, 'sh')
            try:
                day_bars = self.parser.read_day_bars(code, market)
                min5_bars = None
                try:
                    min5_bars = self.parser.read_min5_bars(code, market)
                except FileNotFoundError:
                    pass
                stock_data[code] = {'day_bars': day_bars, 'min5_bars': min5_bars}
            except Exception as e:
                print("Skip %s: %s" % (code, e))

        # Generate rolling windows
        windows = self._generate_windows(start_date, end_date, train_months, test_months)
        print("Rolling windows: %d" % len(windows))
        print()

        # Configurable max hold days for label builder
        # Step 3: Use simple label to avoid ExitManager path dependency
        self.dataset_builder = DatasetBuilder(max_hold_days=hold_days, use_simple_label=True)
        self.hold_days = hold_days

        all_signals = []

        for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
            print("Window %d/%d: train=%s~%s, test=%s~%s" % (
                i + 1, len(windows), train_start, train_end, test_start, test_end))

            # Build training data for this window
            build_input = []
            for code, data in stock_data.items():
                day_bars = [b for b in data['day_bars']
                           if train_start <= (b.dt.date() if hasattr(b.dt, 'date') else b.dt) <= train_end]
                min5_bars = None
                if use_min5 and data.get('min5_bars'):
                    min5_bars = [b for b in data['min5_bars']
                                if train_start <= (b.dt.date() if hasattr(b.dt, 'date') else b.dt) <= train_end]
                if len(day_bars) >= 60:
                    build_input.append({'code': code, 'day_bars': day_bars, 'min5_bars': min5_bars})

            # Step 2: Build all_day_bars for market regime features
            all_day_bars_for_build = {}
            for item in build_input:
                all_day_bars_for_build[item['code']] = item['day_bars']
            
            samples = self.dataset_builder.build(build_input, all_day_bars=all_day_bars_for_build)
            print("  Training samples: %d" % len(samples))

            if len(samples) < 100:
                print("  [SKIP] Too few samples")
                continue

            # Train model
            ranker = LightGBMRanker()
            # 严格按日期分割训练/验证集（避免时间重叠导致的数据泄露）
            sample_dates = sorted(set(s.date for s in samples))
            if len(sample_dates) > 10:
                split_idx = int(len(sample_dates) * 0.9)
                split_date = sample_dates[split_idx]
                train_samples = [s for s in samples if s.date <= split_date]
                val_samples = [s for s in samples if s.date > split_date]
            else:
                # 日期太少时回退到样本数分割
                split = int(len(samples) * 0.9)
                train_samples = samples[:split]
                val_samples = samples[split:]
            
            # 特征降维（可选，默认启用）
            from features.feature_selector import FeatureSelector
            selector = FeatureSelector(k=30)
            try:
                selector.fit_mutual_info(train_samples, ranker.feature_names)
            except Exception:
                selector.fit_lgb_importance(train_samples, ranker.feature_names)
            
            ranker.fit(train_samples, val_samples, num_boost_round=50, feature_selector=selector)

            # Generate signals for test period
            test_signals = self._generate_signals(stock_data, test_start, test_end, ranker)
            all_signals.extend(test_signals)
            print("  Test signals: %d" % len(test_signals))
            print()

        # Run combined backtest
        if not all_signals:
            print("[WARN] No signals generated")
            return {}

        # Build all_day_bars
        all_day_bars = {code: data['day_bars'] for code, data in stock_data.items()}

        engine = BacktestEngine(initial_capital=1_000_000, use_min5_exit=False)
        # Build trading day calendar from all data
        all_dates = set()
        for bars in all_day_bars.values():
            for b in bars:
                d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                all_dates.add(d)
        trading_days = sorted(all_dates)
        result = engine.run(all_signals, all_day_bars, date_range=trading_days)

        print("=" * 60)
        print("Walk-Forward Results")
        print("=" * 60)
        ReportGenerator.print_report(result)

        return {
            'signals': len(all_signals),
            'trades': len(result.trades),
            'total_return': result.total_return(),
            'result': result,
        }

    def _generate_windows(self, start, end, train_months, test_months):
        """Generate rolling train/test windows"""
        windows = []
        current = start

        while True:
            train_start = current
            train_end = current + timedelta(days=train_months * 30)
            test_start = train_end + timedelta(days=1)
            test_end = test_start + timedelta(days=test_months * 30)

            if test_end > end:
                break

            windows.append((train_start, train_end, test_start, test_end))
            current = test_start

        return windows

    def _generate_signals(self, stock_data, start_date, end_date, ranker):
        """Generate signals for a test period using trained ranker"""
        signals = []

        for code, data in stock_data.items():
            day_bars = data['day_bars']
            min5_bars = data.get('min5_bars')

            for b in day_bars:
                d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if not (start_date <= d <= end_date):
                    continue

                # Build pool
                candidates = self.pool_builder.build_pool(code, day_bars, target_date=d, min5_bars=min5_bars)
                if not candidates:
                    continue

                best = max(candidates, key=lambda c: c.score)

                # Weak-stock filter
                # FIX P0-BUG: sector_bars was incorrectly set to day_bars[-60:] (individual stock history)
                # Use empty list as placeholder; real sector data should be passed if available
                score_result = self.scorer.score_stock(code, day_bars, [], target_date=d)
                if not score_result.passed:
                    continue

                # Step 2: Calculate market features for this date
                from features.feature_engine import calc_market_features
                market_stats = calc_market_features(stock_data, d)

                # ML score
                fv = self.feature_engine.extract(code, day_bars, min5_bars, d, market_stats)
                if fv and ranker.model is not None:
                    import numpy as np
                    feature_vec = np.array([
                        fv.to_dict().get(k, 0.0)
                        for k in ranker.feature_names
                    ], dtype=np.float32)
                    ml_score = ranker.predict(feature_vec)
                else:
                    ml_score = best.score

                # Get next trading day (simplified)
                idx = day_bars.index(b)
                next_day = day_bars[idx + 1].dt.date() if idx + 1 < len(day_bars) else d + timedelta(days=1)

                # ATR estimate
                atr = self._estimate_atr(day_bars)

                signals.append(Signal(
                    code=code,
                    date=d,
                    buy_date=next_day,
                    score=ml_score,
                    buy_zone=(-0.01, 0.10),  # Align with rigorous backtest
                    stop_loss=-0.05,
                    take_profit=0.06,
                    hold_time=48 * self.hold_days,
                    confidence=0.7,
                    atr_pct=atr,
                    mode=best.mode,
                    exit_style='baseline',
                    trailing_drop_pct=0.03,
                    max_gap_pct=0.10,
                    pullback_gap_pct=0.03,
                ))

        # Select top 3 per day
        by_date = defaultdict(list)
        for s in signals:
            by_date[s.date].append(s)

        final_signals = []
        for d, day_signals in by_date.items():
            day_signals.sort(key=lambda x: x.score, reverse=True)
            final_signals.extend(day_signals[:3])

        return final_signals

    def _estimate_atr(self, bars, window=20):
        if len(bars) < window + 1:
            return 0.02
        trs = []
        for i in range(-window, 0):
            prev_close = bars[i - 1].close if i > -len(bars) else bars[i].open
            tr = max(bars[i].high - bars[i].low,
                     abs(bars[i].high - prev_close),
                     abs(bars[i].low - prev_close))
            trs.append(tr)
        avg_tr = sum(trs) / len(trs) if trs else 0
        last_close = bars[-1].close
        return avg_tr / last_close if last_close > 0 else 0.02


if __name__ == "__main__":
    validator = WalkForwardValidator()

    from pipeline.end_to_end import EndToEndPipeline
    ep = EndToEndPipeline()
    codes = ep.scan_valid_stocks(max_stocks=200)
    stock_markets = {c: 'sh' for c in codes}

    result = validator.run(codes, stock_markets, train_months=12, test_months=1,
                           start_date=date(2024, 1, 1),
                           end_date=date(2026, 4, 20),
                           use_min5=False,
                           hold_days=5)
