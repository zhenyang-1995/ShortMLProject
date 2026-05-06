"""
End-to-End Backtest Pipeline

Full workflow:
1. Load multi-stock data
2. Filter (whitelist + ST exclusion)
3. Train ML Ranker on historical data
4. Backtest with sentiment timing + candidate pool + ML scoring + multi-layer exits
5. Generate comparison report (baseline vs ML-enhanced)
"""

from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import pickle

from data.tdx_parser import TDXParser, Bar
from features.stock_filter import StockCodeFilter
from features.candidate_pool import CandidatePoolBuilder
from features.stock_scorer import StockScorer
from features.sentiment import SentimentAnalyzer, DailyMarketStats
from features.feature_engine import FeatureEngine
from features.label_builder import LabelBuilder
from models.ranker import DatasetBuilder, LightGBMRanker, TrainingSample
from backtest.engine import BacktestEngine, Signal
from backtest.report import ReportGenerator
from pipeline.enhanced_signal_builder import EnhancedSignalBuilder


class EndToEndPipeline:
    """Complete trading system pipeline"""

    def __init__(self, data_root: str = r"D:\tdx\vipdoc",
                 markets: List[str] = None):
        self.parser = TDXParser(data_root)
        self.markets = markets or ["sh", "sz"]  # Default to dual market
        self.filter = StockCodeFilter()
        self.pool_builder = CandidatePoolBuilder()
        self.scorer = StockScorer()
        self.sentiment = SentimentAnalyzer(Path(data_root))
        self.ranker = LightGBMRanker()
        self.feature_engine = FeatureEngine()
        self.label_builder = LabelBuilder()
        # Step 3: Use simple label to avoid ExitManager path dependency
        self.dataset_builder = DatasetBuilder(use_simple_label=True)

        # Caches
        self.day_bars_cache: Dict[str, List[Bar]] = {}
        self.min5_bars_cache: Dict[str, List[Bar]] = {}

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def load_stock_data(self, codes: List[str],
                        need_min5: bool = True,
                        stock_markets: Dict[str, str] = None) -> Dict[str, Dict]:
        """
        Load day and 5-min bars for given stock codes.

        Args:
            codes: List of stock codes
            need_min5: Whether to load 5-min bars
            stock_markets: {code: market} mapping. Defaults to first market.

        Returns:
            {code: {'day_bars': [...], 'min5_bars': [...]}}
        """
        result = {}
        # Use provided mapping, or fall back to last scanned mapping, or first market
        market_map = stock_markets or getattr(self, '_last_code_market_map', {})
        for code in codes:
            market = market_map.get(code, self.markets[0])
            cache_key = "%s_%s" % (market, code)
            try:
                if cache_key not in self.day_bars_cache:
                    self.day_bars_cache[cache_key] = self.parser.read_day_bars(code, market)
                day_bars = self.day_bars_cache[cache_key]

                min5_bars = None
                if need_min5:
                    if cache_key not in self.min5_bars_cache:
                        try:
                            self.min5_bars_cache[cache_key] = self.parser.read_min5_bars(code, market)
                        except FileNotFoundError:
                            pass
                    min5_bars = self.min5_bars_cache.get(cache_key)

                result[code] = {
                    'day_bars': day_bars,
                    'min5_bars': min5_bars,
                }
            except Exception as e:
                print("  Skip %s: %s" % (code, e))
                continue

        return result

    def scan_valid_stocks(self, max_stocks: int = 50, markets: List[str] = None) -> List[str]:
        """Scan market(s) for valid A股 stocks, sampling across prefixes.
        
        Also stores the code->market mapping in self._last_code_market_map
        so load_stock_data can automatically use the correct market.
        """
        from collections import defaultdict
        prefix_buckets = defaultdict(list)
        code_market_map = {}

        markets = markets or self.markets
        for market in markets:
            for code, m, filepath in self.parser.iter_all_stocks(market, "day"):
                is_valid, reason = self.filter.is_valid_stock(code, m)
                if is_valid:
                    prefix = code[:3]
                    prefix_buckets[(m, prefix)].append(code)
                    code_market_map[code] = m

        # Round-robin sampling across prefixes for diversity
        codes = []
        keys = sorted(prefix_buckets.keys())
        idx = 0
        while len(codes) < max_stocks:
            added = False
            for k in keys:
                if idx < len(prefix_buckets[k]) and len(codes) < max_stocks:
                    code = prefix_buckets[k][idx]
                    codes.append(code)
                    added = True
            idx += 1
            if not added:
                break

        # Store market mapping for load_stock_data to use automatically
        self._last_code_market_map = {c: code_market_map[c] for c in codes if c in code_market_map}
        return codes

    # ------------------------------------------------------------------
    # ML Training
    # ------------------------------------------------------------------
    def train_ranker(self, stock_data: Dict[str, Dict],
                     train_end_date: Optional[date] = None,
                     use_feature_selection: bool = False) -> Dict:
        """
        Train ML Ranker on historical data.

        Args:
            stock_data: Output from load_stock_data
            train_end_date: Last date for training data

        Returns:
            Training metrics dict
        """
        print("Building training dataset...")

        # Build dataset
        build_input = []
        for code, data in stock_data.items():
            day_bars = data['day_bars']
            min5_bars = data.get('min5_bars')

            # Filter by date if needed
            if train_end_date:
                day_bars = [b for b in day_bars
                           if (b.dt.date() if hasattr(b.dt, 'date') else b.dt) <= train_end_date]
                if min5_bars:
                    min5_bars = [b for b in min5_bars
                                if (b.dt.date() if hasattr(b.dt, 'date') else b.dt) <= train_end_date]

            if len(day_bars) < 60:
                continue

            build_input.append({
                'code': code,
                'day_bars': day_bars,
                'min5_bars': min5_bars,
            })

        # Step 2: Build all_day_bars dict for market regime features
        all_day_bars_for_build = {}
        for item in build_input:
            all_day_bars_for_build[item['code']] = item['day_bars']
        
        samples = self.dataset_builder.build(build_input, all_day_bars=all_day_bars_for_build)
        print("  Total samples: %d" % len(samples))

        if len(samples) < 100:
            print("  [WARN] Too few samples for training")
            return {}

        # Split: 80% train, 20% val (by time)
        split_idx = int(len(samples) * 0.8)
        train_samples = samples[:split_idx]
        val_samples = samples[split_idx:]

        print("  Train: %d, Val: %d" % (len(train_samples), len(val_samples)))

        # 特征降维（可选）
        selector = None
        if use_feature_selection:
            from features.feature_selector import FeatureSelector
            selector = FeatureSelector(k=30)
            try:
                selector.fit_mutual_info(train_samples, self.ranker.feature_names)
            except Exception as e:
                print("  Feature selection fallback to LGB importance:", e)
                selector.fit_lgb_importance(train_samples, self.ranker.feature_names)

        # Train
        history = self.ranker.fit(train_samples, val_samples, num_boost_round=100, feature_selector=selector)

        # Evaluate
        from models.ranker import evaluate_ranker
        metrics = evaluate_ranker(self.ranker, val_samples)

        print("  Top-1 accuracy: %.1f%%" % (metrics['top1_accuracy'] * 100))
        print("  Top-3 pos rate: %.1f%%" % (metrics['top3_positive_rate'] * 100))

        return {
            'train_samples': len(train_samples),
            'val_samples': len(val_samples),
            **metrics,
            **history,
        }

    # ------------------------------------------------------------------
    # Backtest
    # ------------------------------------------------------------------
    def backtest(self, stock_data: Dict[str, Dict],
                 start_date: date,
                 end_date: date,
                 use_ml: bool = True,
                 use_min5_exit: bool = False,
                 skip_sentiment: bool = False,
                 use_enhanced: bool = False,
                 use_early_leader: bool = False,
                 ml_mode: str = 'bonus') -> Dict:
        """
        Run end-to-end backtest.

        Args:
            stock_data: {code: {'day_bars': [...], 'min5_bars': [...]}}
            start_date: Backtest start
            end_date: Backtest end
            use_ml: Whether to use ML ranker for scoring
            use_min5_exit: Whether to use 5-min exit

        Returns:
            BacktestResult
        """
        print("Running backtest: %s to %s (ML=%s, Min5Exit=%s, Enhanced=%s)" % (
            start_date, end_date, use_ml, use_min5_exit, use_enhanced))

        # Build trading day calendar
        all_dates = set()
        for data in stock_data.values():
            for b in data['day_bars']:
                d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                if start_date <= d <= end_date:
                    all_dates.add(d)
        trading_days = sorted(all_dates)

        if not trading_days:
            raise ValueError("No trading days in range")

        # Build all_day_bars for backtest engine
        all_day_bars = {}
        for code, data in stock_data.items():
            all_day_bars[code] = data['day_bars']

        # Build all_min5_bars if needed
        all_min5_bars = {}
        if use_min5_exit:
            for code, data in stock_data.items():
                if data.get('min5_bars'):
                    all_min5_bars[code] = data['min5_bars']

        # Generate signals for each trading day
        signals = []
        
        # 增强版信号生成器(如启用)
        enhanced_builder = None
        if use_enhanced:
            optimal_weights = {'price': 30, 'volume': 15, 'structure': 30, 'status': 15, 'emotion': 10}
            enhanced_builder = EnhancedSignalBuilder(
                optimal_weights=optimal_weights,
                max_signals_per_day=5,
                use_power_features=True,
                use_fusion=True,
                use_early_leader=use_early_leader,
                ml_mode=ml_mode
            )
        
        for i, today in enumerate(trading_days):
            # Skip first few days (need history for feature calc)
            if i < 30:
                continue

            # Sentiment check
            # Build market stats for today
            stats = self.sentiment.calc_daily_stats(today, all_day_bars)
            recent_stats = self._get_recent_stats(trading_days, all_day_bars, today, i)
            sentiment = self.sentiment.classify_regime(stats, recent_stats)

            if not skip_sentiment and not sentiment.can_trade:
                continue

            # ============================================================
            # 增强版信号生成
            # ============================================================
            if use_enhanced and enhanced_builder:
                # 截断数据到今日
                truncated_day_bars = {}
                truncated_min5_bars = {}
                for code, bars in all_day_bars.items():
                    tb = [b for b in bars if (b.dt.date() if hasattr(b.dt, 'date') else b.dt) <= today]
                    if len(tb) >= 20:
                        truncated_day_bars[code] = tb
                for code, bars in all_min5_bars.items():
                    tm = [b for b in bars if (b.dt.date() if hasattr(b.dt, 'date') else b.dt) <= today]
                    if len(tm) >= 20:
                        truncated_min5_bars[code] = tm
                
                # FIX P0-BUG-2: 增强版流程也需要计算并传入ML分数
                # Step 2: Calculate market features for today
                from features.feature_engine import calc_market_features
                market_stats_for_ml = calc_market_features(truncated_day_bars, today)
                
                ml_scores = {}
                if use_ml and self.ranker.model is not None:
                    import numpy as np
                    for code, bars in truncated_day_bars.items():
                        min5 = truncated_min5_bars.get(code)
                        fv = self.feature_engine.extract(code, bars, min5, today, market_stats_for_ml)
                        if fv:
                            fv_dict = fv.to_dict()
                            feature_vec = np.array([
                                fv_dict.get(k, 0.0)
                                for k in self.ranker.feature_names
                            ], dtype=np.float32)
                            ml_scores[code] = self.ranker.predict(feature_vec)
                
                market_stats_dict = {
                    'up_ratio': getattr(stats, 'up_stocks', stats.up_5pct * 3) / max(1, stats.total_stocks),
                    'limit_up_count': stats.limit_up,
                    'limit_down_count': stats.limit_down,
                    'prev_limit_up_perf': stats.prev_limit_up_perf,
                    'max_consecutive': stats.max_consecutive,
                }
                
                daily_signals, meta = enhanced_builder.build_signals(
                    target_date=today,
                    all_day_bars=truncated_day_bars,
                    all_min5_bars=truncated_min5_bars if truncated_min5_bars else None,
                    ml_scores=ml_scores,
                    market_regime=sentiment.regime if sentiment.regime in ('bull', 'bear') else 'neutral',
                    market_stats=market_stats_dict
                )
                
                # 修正buy_date为下一个交易日
                next_day = self._next_trading_day(today, trading_days)
                for s in daily_signals:
                    s.buy_date = next_day
                
                signals.extend(daily_signals)
                continue
            
            # ============================================================
            # 经典版信号生成
            # ============================================================
            daily_signals = []
            for code, data in stock_data.items():
                day_bars = data['day_bars']
                min5_bars = data.get('min5_bars')

                # Build pool
                candidates = self.pool_builder.build_pool(code, day_bars, target_date=today, min5_bars=min5_bars)
                if not candidates:
                    continue

                # Take best candidate
                best = max(candidates, key=lambda c: c.score)

                # Score with stock_scorer (weak-stock elimination)
                # Use self as sector proxy for simplicity
                score_result = self.scorer.score_stock(code, day_bars, day_bars[-60:], target_date=today)
                if not score_result.passed:
                    continue

                # ML scoring
                ml_score = best.score
                if use_ml and self.ranker.model is not None:
                    # Step 2: Calculate market features for today
                    from features.feature_engine import calc_market_features
                    market_stats = calc_market_features(all_day_bars, today)
                    
                    # Extract features for today with market regime
                    fv = self.feature_engine.extract(code, day_bars, min5_bars, today, market_stats)
                    if fv:
                        import numpy as np
                        fv_dict = fv.to_dict()
                        # 使用ranker当前的feature_names（支持特征降维后）
                        feature_vec = np.array([
                            fv_dict.get(k, 0.0)
                            for k in self.ranker.feature_names
                        ], dtype=np.float32)
                        ml_score = self.ranker.predict(feature_vec)

                # Create signal
                # Buy zone: -1% to +4% (default)
                # Dynamic stop/take based on ATR
                today_bar = self._find_bar(day_bars, today)
                if today_bar is None:
                    continue

                atr = self._estimate_atr(day_bars)
                signal = Signal(
                    code=code,
                    date=today,
                    buy_date=self._next_trading_day(today, trading_days),
                    score=ml_score,
                    buy_zone=(-0.01, 0.04),
                    stop_loss=-1.5 * atr,
                    take_profit=3.0 * atr,
                    hold_time=48 * 2,  # 2 trading days in 5-min bars
                    confidence=0.7,
                    atr_pct=atr,
                    mode=best.mode
                )
                daily_signals.append(signal)

            # Select top 3 signals
            daily_signals.sort(key=lambda s: s.score, reverse=True)
            signals.extend(daily_signals[:3])

        # Run backtest
        engine = BacktestEngine(initial_capital=1_000_000, use_min5_exit=use_min5_exit)
        result = engine.run(signals, all_day_bars, all_min5_bars=all_min5_bars if use_min5_exit else None)

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _get_recent_stats(self, trading_days, all_day_bars, today, idx):
        """Get recent market stats for sentiment analysis"""
        recent = []
        for j in range(max(0, idx - 10), idx):
            d = trading_days[j]
            stats = self.sentiment.calc_daily_stats(d, all_day_bars)
            recent.append(stats)
        return recent

    def _find_bar(self, bars, target_date):
        for b in bars:
            d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
            if d == target_date:
                return b
        return None

    def _next_trading_day(self, current, trading_days):
        for i, d in enumerate(trading_days):
            if d == current and i + 1 < len(trading_days):
                return trading_days[i + 1]
        return current + timedelta(days=1)

    def _estimate_atr(self, bars, window=20):
        """Estimate ATR from recent bars"""
        if len(bars) < window + 1:
            return 0.02
        trs = []
        for i in range(-window, 0):
            if i == -window:
                prev_close = bars[i - 1].close if len(bars) >= abs(i) + 1 else bars[i].open
            else:
                prev_close = bars[i - 1].close
            high_low = bars[i].high - bars[i].low
            high_close = abs(bars[i].high - prev_close)
            low_close = abs(bars[i].low - prev_close)
            trs.append(max(high_low, high_close, low_close))
        avg_tr = sum(trs) / len(trs) if trs else 0
        last_close = bars[-1].close
        return avg_tr / last_close if last_close > 0 else 0.02


# ----------------------------------------------------------------------
# Comparison runner
# ----------------------------------------------------------------------
def run_comparison(data_root: str = r"D:\tdx\vipdoc",
                   market: str = "sh",
                   max_stocks: int = 30,
                   train_end: date = date(2025, 1, 1),
                   test_start: date = date(2025, 1, 2),
                   test_end: date = date(2026, 4, 20),
                   use_enhanced: bool = False):
    """
    Run full comparison: Baseline vs ML-enhanced vs Enhanced(Phase3/4/5)
    """
    print("=" * 60)
    print("End-to-End Backtest Comparison")
    if use_enhanced:
        print("[ENHANCED MODE: Phase 3/4/5 Integrated]")
    print("=" * 60)

    pipeline = EndToEndPipeline(data_root, market)

    # 1. Scan valid stocks
    print("\n[1/4] Scanning valid stocks...")
    codes = pipeline.scan_valid_stocks(max_stocks=max_stocks)
    print("  Selected %d stocks" % len(codes))

    # 2. Load data
    print("\n[2/4] Loading data...")
    stock_data = pipeline.load_stock_data(codes, need_min5=False)
    print("  Loaded %d stocks" % len(stock_data))

    # 3. Train ML ranker
    print("\n[3/4] Training ML Ranker (up to %s)..." % train_end)
    metrics = pipeline.train_ranker(stock_data, train_end_date=train_end)
    print("  Training complete")

    # 4. Backtest: Baseline
    print("\n[4/4] Backtesting: Baseline (no ML)...")
    baseline_result = pipeline.backtest(
        stock_data, test_start, test_end,
        use_ml=False, use_min5_exit=False
    )

    # 5. Backtest: ML-enhanced
    print("\n[5/4] Backtesting: ML-enhanced...")
    ml_result = pipeline.backtest(
        stock_data, test_start, test_end,
        use_ml=True, use_min5_exit=False
    )

    results = [baseline_result, ml_result]
    labels = ['Baseline', 'ML-Enhanced']

    # 6. Backtest: Enhanced (Phase 3/4/5)
    if use_enhanced:
        print("\n[6/4] Backtesting: Enhanced (Phase 3/4/5)...")
        enhanced_result = pipeline.backtest(
            stock_data, test_start, test_end,
            use_ml=True, use_min5_exit=False, use_enhanced=True
        )
        results.append(enhanced_result)
        labels.append('Enhanced')

    # 7. Report
    print("\n" + "=" * 60)
    print("RESULTS COMPARISON")
    print("=" * 60)

    for label, result in zip(labels, results):
        print("\n--- %s ---" % label)
        ReportGenerator.print_report(result)

    print("\n--- Delta ---")
    baseline_ret = baseline_result.total_return()
    for label, result in zip(labels[1:], results[1:]):
        ret = result.total_return()
        print("%-15s return: %.2f%% (delta: %+.2f%%)" % (label, ret * 100, (ret - baseline_ret) * 100))

    return baseline_result, ml_result


if __name__ == "__main__":
    run_comparison()
