import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
from datetime import date
from experiments.daily_selector import (
    load_all_market_data, FusionScorer, MarketRiskGuard, DynamicPoolBuilder,
    POOL_CONFIG, MIN_CANDIDATES, MIN_SCORE_THRESHOLD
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

for model_name, model_path in [
    ('OLD', r"D:\ShortMLProject\data\training\ranker_clean.pkl"),
    ('NEW', r"D:\ShortMLProject\data\training\ranker_clean_2025.pkl"),
]:
    print(f'\n=== {model_name} MODEL ({model_path}) ===')
    scorer = FusionScorer(model_path)
    for mode in ['none', 'a']:
        ranked = scorer.score_pool(all_day_bars, trading_date, pool, risk['market_score'], filter_mode=mode)
        max_score = ranked[0]["score"] if ranked else 0
        above_07 = sum(1 for r in ranked if r["score"] >= 0.7)
        print(f'  filter_mode={mode}: ranked={len(ranked)}, max_score={max_score:.4f}, above_0.7={above_07}')
        if ranked:
            for i, r in enumerate(ranked[:3]):
                print(f'    {i+1}. {r["code"]}: score={r["score"]:.4f}, fm={r["fm_score"]:.4f}, ml={r["ml_score"]:.4f}, bonus={r["limit_up_bonus"]:.4f}')
