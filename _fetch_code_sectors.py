"""
获取信号中出现的所有股票的真实行业分类。
"""
import akshare as ak
import json, glob, time

# 收集所有信号中的唯一代码
files = glob.glob('signals/signal_*.json')
all_codes = set()
for f in files:
    with open(f, 'r', encoding='utf-8') as fp:
        data = json.load(fp)
    if isinstance(data, dict) and 'buy_signals' in data:
        for s in data['buy_signals']:
            all_codes.add(s['code'])

codes = sorted(list(all_codes))
print(f"信号文件数: {len(files)}, 唯一股票代码数: {len(codes)}")

# 逐个获取行业信息
mapping = {}
for code in codes:
    try:
        df = ak.stock_individual_info_em(symbol=code)
        # df有两列: item和value
        items = dict(zip(df['item'], df['value']))
        sector = items.get('行业', '未知')
        mapping[code] = sector
        print(f"{code} -> {sector}")
    except Exception as e:
        print(f"{code} -> ERROR: {e}")
        mapping[code] = '未知'
    time.sleep(0.3)

# 保存
out_path = 'data/cache/code_to_sector.json'
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)
print(f"\n映射已保存到 {out_path}")
