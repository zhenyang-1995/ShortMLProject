import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
from datetime import date
from experiments.daily_selector import (
    load_all_market_data, FusionScorer, MarketRiskGuard, DynamicPoolBuilder,
    POOL_CONFIG, MODEL_PATH, MIN_CANDIDATES, MIN_SCORE_THRESHOLD
)

all_day_bars = load_all_market_data()
print(f'Loaded {len(all_day_bars)} stocks')

trading_date = date(2026, 4, 27)
risk_guard = MarketRiskGuard()
risk = risk_guard.analyze(all_day_bars, trading_date)
print(f'Market score: {risk["market_score"]}, max_positions: {risk["max_positions"]}')

pool_builder = DynamicPoolBuilder(**POOL_CONFIG)
pool = pool_builder.build_pool(all_day_bars, trading_date)
print(f'Pool size: {len(pool)}')

scorer = FusionScorer(MODEL_PATH)
ranked = scorer.score_pool(all_day_bars, trading_date, pool, risk['market_score'], filter_mode='a')
print(f'Ranked: {len(ranked)}')
if ranked:
    print(f'Top 5 scores:')
    for i, r in enumerate(ranked[:5]):
        print(f'  {i+1}. {r["code"]}: score={r["score"]:.4f}, fm={r["fm_score"]:.4f}, ml={r["ml_score"]:.4f}, bonus={r["limit_up_bonus"]:.4f}')
    print(f'Max score: {ranked[0]["score"]:.4f}')
    print(f'Above 0.7: {sum(1 for r in ranked if r["score"] >= 0.7)}')
else:
    print('No ranked candidates!')
