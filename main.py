"""
Short-term ML Stock Selection Pipeline
盘后选股主流程

Usage:
    python main.py --date 20260420 --market sh
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

import argparse
from datetime import datetime, date
from pathlib import Path

from data import TDXParser, DataCache
from features.sentiment import SentimentAnalyzer, DailyMarketStats
from features.stock_scorer import StockScorer, WeakStockFilter
from features.candidate_pool import CandidatePoolBuilder
from features.stock_filter import StockCodeFilter
from pipeline.enhanced_signal_builder import EnhancedSignalBuilder


def load_all_day_bars(parser: TDXParser, markets=None, max_stocks: int = None):
    """加载多市场所有股票的日线数据（默认SH+SZ，排除科创板/创业板）"""
    all_bars = {}
    count = 0
    markets = markets or ['sh', 'sz']
    
    for market in markets:
        print(f"Loading daily bars for market: {market}...")
        for code, mkt, filepath in parser.iter_all_stocks(market, 'day'):
            # 只保留主板：SH(60)/SZ(00/001/002/003)，排除科创板(68)和创业板(30)
            if market == 'sh' and not code.startswith('60'):
                continue
            if market == 'sz' and not (code.startswith('00') or code.startswith('002') or code.startswith('003')):
                continue
            try:
                bars = parser.read_day_bars(code, mkt)
                if len(bars) >= 20:
                    all_bars[code] = bars
                    count += 1
                    if count % 500 == 0:
                        print(f"  Loaded {count} stocks...")
                    if max_stocks and count >= max_stocks:
                        break
            except Exception as e:
                pass
        print(f"  Market {market} loaded. Total so far: {count}")
    
    print(f"Total loaded across all markets: {count} stocks")
    return all_bars


def _get_latest_trading_day(parser: TDXParser, markets=None) -> date:
    """从数据中获取最新交易日"""
    markets = markets or ['sh', 'sz']
    latest = None
    for market in markets:
        for code, mkt, filepath in parser.iter_all_stocks(market, 'day'):
            try:
                bars = parser.read_day_bars(code, mkt)
                if bars:
                    d = bars[-1].dt.date() if hasattr(bars[-1].dt, 'date') else bars[-1].dt
                    if latest is None or d > latest:
                        latest = d
            except Exception:
                pass
    return latest


def run_pipeline(target_date: date, markets=None, max_stocks: int = None,
                 use_enhanced: bool = False):
    """
    执行盘后选股流程
    
    Args:
        target_date: 目标日期 (T日收盘后选股，T+1日开盘买入)
        markets: 市场列表，默认['sh', 'sz']
        max_stocks: 最大加载股票数（用于测试）
        use_enhanced: 是否使用增强版流程(Phase3/4/5集成)
    """
    markets = markets or ['sh', 'sz']
    print("=" * 60)
    print(f"Stock Selection Pipeline {'[ENHANCED]' if use_enhanced else '[CLASSIC]'}")
    print(f"Target Date: {target_date}")
    print(f"Markets: {', '.join(markets)}")
    print("=" * 60)
    
    # Step 1: 初始化
    parser = TDXParser(use_cache=True)
    cache = DataCache()
    print(f"\n[Step 1] Cache info: {cache.get_cache_info()}")
    
    # Step 2: 加载所有股票日线数据（多市场）
    all_bars = load_all_day_bars(parser, markets, max_stocks)
    
    # Step 2.5: 代码过滤（排除可转债/逆回购/指数等非股票，已内置科创板/创业板排除）
    print("\n[Step 2.5] Stock Code Filtering...")
    # Multi-market filter
    all_bars_filtered = {}
    excluded_codes = []
    for code, bars in all_bars.items():
        mkt = 'sh' if code.startswith('6') else 'sz' if code.startswith('0') or code.startswith('3') else 'sh'
        is_valid, reason = StockCodeFilter.is_valid_stock(code, mkt)
        if is_valid:
            all_bars_filtered[code] = bars
        else:
            excluded_codes.append((code, reason))
    all_bars = all_bars_filtered
    print(f"  Excluded non-stock codes: {len(excluded_codes)}")
    if excluded_codes[:5]:
        for code, reason in excluded_codes[:5]:
            print(f"    {code}: {reason}")
    
    # Step 2.6: 过滤疑似ST股
    print("\n[Step 2.6] ST Stock Filtering...")
    all_bars, st_excluded = StockCodeFilter.filter_st_stocks(all_bars)
    print(f"  Excluded likely ST stocks: {len(st_excluded)}")
    if st_excluded[:5]:
        for code, reason in st_excluded[:5]:
            print(f"    {code}: {reason}")
    print(f"  Remaining valid stocks: {len(all_bars)}")
    
    # Cross-market summary
    sh_count = sum(1 for c in all_bars if c.startswith('6'))
    sz_count = sum(1 for c in all_bars if c.startswith('0'))
    print(f"  SH stocks: {sh_count}, SZ stocks: {sz_count}")
    
    # Step 3: 情绪择时
    print("\n[Step 2] Sentiment Analysis...")
    sentiment = SentimentAnalyzer(parser.DATA_ROOT)
    
    # 计算最近5个交易日的市场统计（用于趋势判断）
    # 从所有股票的bar列表中提取交易日列表
    trading_days = set()
    for bars in all_bars.values():
        for b in bars:
            trading_days.add(b.dt.date())
    trading_days = sorted(trading_days)
    
    # 找到target_date在交易日列表中的位置
    if target_date not in trading_days:
        # 自动回退到最近的前一个交易日
        valid_days = [d for d in trading_days if d <= target_date]
        if not valid_days:
            print(f"\n[ERROR] No trading data available before {target_date}")
            return []
        fallback_date = valid_days[-1]
        print(f"\n[WARN] Target date {target_date} not found, fallback to latest trading day: {fallback_date}")
        target_date = fallback_date
    
    target_idx = trading_days.index(target_date)
    recent_days = trading_days[max(0, target_idx-4):target_idx+1]
    
    recent_stats = []
    for d in recent_days:
        s = sentiment.calc_daily_stats(d, all_bars)
        recent_stats.append(s)
        if d == target_date:
            stats = s
    
    signal = sentiment.classify_regime(stats, recent_stats)
    print(f"  Date: {target_date}")
    print(f"  Total stocks: {stats.total_stocks}")
    print(f"  Limit-up: {stats.limit_up}")
    print(f"  Limit-down: {stats.limit_down}")
    print(f"  Up >5%: {stats.up_5pct}")
    print(f"  Down >5%: {stats.down_5pct}")
    print(f"  Broken limit-up: {stats.broken_limit_up}")
    print(f"  Prev limit-up perf: {stats.prev_limit_up_perf*100:.2f}%")
    print(f"  Max consecutive: {stats.max_consecutive}")
    print(f"  Regime: {signal.regime}")
    print(f"  Score: {signal.score}")
    print(f"  Can Trade: {signal.can_trade}")
    print(f"  Reason: {signal.reason}")
    
    # ================================================================
    # 增强版流程 (Phase 3/4/5 集成)
    # ================================================================
    if use_enhanced:
        print("\n[Step 3-6 ENHANCED] Integrated Signal Generation...")
        
        if not signal.can_trade:
            print("\n[RESULT] Sentiment blocks trading - No enhanced signals.")
            return []
        
        # 加载5分钟数据(如可用)
        all_min5 = {}
        for code in list(all_bars.keys())[:500] if max_stocks else all_bars.keys():
            try:
                m5 = parser.read_min5_bars(code, market)
                if m5:
                    all_min5[code] = m5
            except Exception:
                pass
        
        # 使用Grid Search验证的最优权重
        optimal_weights = {'price': 30, 'volume': 15, 'structure': 30, 'status': 15, 'emotion': 10}
        builder = EnhancedSignalBuilder(optimal_weights=optimal_weights, max_signals_per_day=10)
        
        # 构建market_stats dict
        up_ratio = stats.up_stocks / max(1, stats.total_stocks) if stats.up_stocks else stats.up_5pct / max(1, stats.total_stocks)
        market_stats_dict = {
            'up_ratio': up_ratio,
            'limit_up_count': stats.limit_up,
            'limit_down_count': stats.limit_down,
            'prev_limit_up_perf': stats.prev_limit_up_perf,
            'max_consecutive': stats.max_consecutive,
        }
        
        signals, meta = builder.build_signals(
            target_date=target_date,
            all_day_bars=all_bars,
            all_min5_bars=all_min5,
            market_regime=signal.regime if signal.regime in ('bull', 'bear') else 'neutral',
            market_stats=market_stats_dict
        )
        
        # DEBUG: print all steps with safe encoding
        print("\n  [Meta Steps]")
        for step in meta['steps']:
            try:
                print(f"    - {step}")
            except UnicodeEncodeError:
                print(f"    - [encode error]")
        
        if not signals:
            print("\n[RESULT] No enhanced signals generated.")
            # DEBUG: show why candidates were filtered
            if meta.get('top_candidates'):
                print(f"\n  [DEBUG] Top candidates exist but no signals: {len(meta['top_candidates'])}")
                for c in meta['top_candidates'][:5]:
                    print(f"    {c['code']}: tier={c['tier']} score={c['score']}")
            return []
        
        print(f"\n  [Enhanced Signals] Top {len(signals)}:")
        print(f"  {'Rank':<6}{'Code':<10}{'Tier':<8}{'Score':<10}{'Mode':<15}")
        print(f"  {'-'*50}")
        for i, s in enumerate(signals, 1):
            print(f"  {i:<6}{s.code:<10}{s.dragon_tier:<8}{s.score:<10.2f}{s.mode:<15}")
        
        # 打印详细评分
        if meta.get('top_candidates'):
            print(f"\n  [Score Breakdown]")
            for c in meta['top_candidates']:
                ml_str = f" ML={c['ml']:.2f}" if c['ml'] is not None else ""
                print(f"    {c['code']}: Tier={c['tier']} Total={c['score']:.1f}"
                      f" (FiveDim={c['five']:.1f} FM={c['fm']:.1f}{ml_str})")
        
        print("\n[RESULT] Enhanced pipeline completed.")
        return signals
    
    if not signal.can_trade:
        print("\n[RESULT] EMPTY day - No trading signals.")
        # Continue to show candidate pool for analysis even on empty days
        print("\n[Step 3-5] Still running candidate analysis for reference...")
    
    # ================================================================
    # 经典版流程 (原逻辑)
    # ================================================================
    # Step 4: 弱势股排除
    print("\n[Step 3] Weak Stock Filtering...")
    strong_bars = {}
    eliminated = []
    for code, bars in all_bars.items():
        should_elim, reason = WeakStockFilter.should_eliminate(code, bars, target_date=target_date)
        if should_elim:
            eliminated.append((code, reason))
        else:
            strong_bars[code] = bars
    
    print(f"  Eliminated: {len(eliminated)} stocks")
    print(f"  Remaining: {len(strong_bars)} stocks")
    
    # Step 5: 强势股分级评分
    print("\n[Step 4] Strong Stock Scoring...")
    scorer = StockScorer()
    
    # TODO: 需要板块映射数据
    sector_map = {}  # {code: sector_code}
    sector_bars = {}  # {sector_code: [Bar, ...]}
    
    # 简化：暂时不用板块数据，用空列表
    passed_stocks = []
    for code, bars in strong_bars.items():
        result = scorer.score_stock(code, bars, [], target_date=target_date, sector_code=None)
        if result.passed:
            passed_stocks.append(result)
    
    # 按评分降序
    passed_stocks.sort(key=lambda r: r.score, reverse=True)
    print(f"  Passed scoring: {len(passed_stocks)} stocks")
    print(f"  Top 10:")
    for r in passed_stocks[:10]:
        print(f"    {r.code}: score={r.score}, checks={r.checks}")
    
    # Step 6: 候选池模式识别
    print("\n[Step 5] Pattern Recognition...")
    pool_builder = CandidatePoolBuilder()
    all_candidates = []
    
    for code, bars in strong_bars.items():
        candidates = pool_builder.build_pool(code, bars, target_date=target_date)
        all_candidates.extend(candidates)
    
    # 按模式分组，取每组Top N
    mode_candidates = {}
    for c in all_candidates:
        if c.mode not in mode_candidates:
            mode_candidates[c.mode] = []
        mode_candidates[c.mode].append(c)
    
    for mode, cands in mode_candidates.items():
        cands.sort(key=lambda x: x.score, reverse=True)
        mode_candidates[mode] = cands[:20]  # 每模式最多20只
    
    print(f"  Total patterns found: {len(all_candidates)}")
    for mode, cands in mode_candidates.items():
        print(f"    {mode}: {len(cands)} candidates")
        for c in cands[:3]:
            print(f"      {c.code}: score={c.score:.1f}")
    
    # Step 7: 综合评分排序（简化版）
    print("\n[Step 6] Final Ranking...")
    # TODO: 综合强势股评分 + 模式评分 + 情绪权重
    
    print("\n[RESULT] Pipeline completed.")
    return mode_candidates


def main():
    parser = argparse.ArgumentParser(description='Short-term ML Stock Selection (Dual Market SH+SZ)')
    parser.add_argument('--date', type=str, default=None,
                       help='Target date (YYYYMMDD). Default: latest trading day in data')
    parser.add_argument('--max-stocks', type=int, default=None,
                       help='Max stocks to load (for testing)')
    parser.add_argument('--enhanced', action='store_true', default=True,
                       help='Use enhanced pipeline with Phase 3/4/5 modules (default: True)')
    parser.add_argument('--classic', action='store_true',
                       help='Use classic pipeline instead of enhanced')
    
    args = parser.parse_args()
    
    if args.date:
        target_date = datetime.strptime(args.date, '%Y%m%d').date()
    else:
        # 默认使用数据中最新的交易日（盘后运行时自动找到最近一天）
        print("[INFO] No date specified, finding latest trading day from data...")
        temp_parser = TDXParser(use_cache=True)
        target_date = _get_latest_trading_day(temp_parser)
        if target_date is None:
            print("[ERROR] No trading data found")
            return
        print(f"[INFO] Using latest trading day: {target_date}")
    
    use_enhanced = args.enhanced and not args.classic
    run_pipeline(target_date, max_stocks=args.max_stocks, use_enhanced=use_enhanced)


if __name__ == '__main__':
    main()
