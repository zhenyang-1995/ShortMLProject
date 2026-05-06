import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
from datetime import date
from experiments.daily_selector import load_all_market_data, FusionScorer, MarketRiskGuard, DynamicPoolBuilder, POOL_CONFIG, MODEL_PATH

all_day_bars = load_all_market_data()
trading_date = date(2026, 4, 27)
risk_guard = MarketRiskGuard()
risk = risk_guard.analyze(all_day_bars, trading_date)
pool_builder = DynamicPoolBuilder(**POOL_CONFIG)
pool = pool_builder.build_pool(all_day_bars, trading_date)
scorer = FusionScorer(MODEL_PATH)
ranked = scorer.score_pool(all_day_bars, trading_date, pool, risk['market_score'], filter_mode='a')
print(f'Total ranked: {len(ranked)}')
for thresh in [0.7, 0.65, 0.6, 0.55, 0.5]:
    above = [r for r in ranked if r['score'] >= thresh]
    print(f'Above {thresh}: {len(above)}')
    if above:
        print(f'  Top: {above[0]["code"]} score={above[0]["score"]:.4f}')
