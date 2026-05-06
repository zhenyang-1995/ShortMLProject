# -*- coding: utf-8 -*-
"""用tushare股票基础数据建立完整映射"""
import pandas as pd
import json

df = pd.read_csv('tushare_stock_basic_20260429164241.csv')

# symbol格式化为6位字符串
df['code'] = df['symbol'].astype(str).str.zfill(6)

# 建立映射
sector_mapping = dict(zip(df['code'], df['industry']))
name_mapping = dict(zip(df['code'], df['name']))

# ST标记：名称包含 *ST 或 ST
is_st = df['name'].str.contains(r'\*?ST', regex=True, na=False)
st_codes = set(df.loc[is_st, 'code'].tolist())

print(f"总股票数: {len(df)}")
print(f"行业数: {df['industry'].nunique()}")
print(f"ST股数: {len(st_codes)}")

# 保存
with open('data/cache/code_to_sector_tushare.json', 'w', encoding='utf-8') as f:
    json.dump(sector_mapping, f, ensure_ascii=False, indent=2)

with open('data/cache/st_codes_tushare.json', 'w', encoding='utf-8') as f:
    json.dump(sorted(list(st_codes)), f, ensure_ascii=False, indent=2)

print("映射已保存到 data/cache/")

# 验证信号股票覆盖
import glob
files = glob.glob('signals/signal_*.json')
all_codes = set()
for f in files:
    with open(f, 'r', encoding='utf-8') as fp:
        data = json.load(fp)
    if isinstance(data, dict) and 'buy_signals' in data:
        for s in data['buy_signals']:
            all_codes.add(s['code'])

covered = [c for c in all_codes if c in sector_mapping]
uncovered = [c for c in all_codes if c not in sector_mapping]
st_in_signals = [c for c in all_codes if c in st_codes]

print(f"\n信号股票: {len(all_codes)} 只")
print(f"已覆盖: {len(covered)} 只")
print(f"未覆盖: {uncovered}")
print(f"ST股: {st_in_signals}")

# 打印映射示例
for code in sorted(list(all_codes))[:10]:
    print(f"  {code} -> {sector_mapping.get(code, '未知')} ({name_mapping.get(code, '未知')})")
