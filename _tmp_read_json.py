import json
with open('data/cache/sector_concentration_zt.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
for d in data:
    print(f"{d['date']}: 涨停{d['total_zt']}只, 集中板块: {d['hot_sectors']}")
    print(f"  TOP10分布: {d['sector_dist']}")
