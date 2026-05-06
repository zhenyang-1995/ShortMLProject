import json
with open('data/cache/code_to_sector_from_zt.json', 'r', encoding='utf-8') as f:
    mapping = json.load(f)
print(f"总映射数: {len(mapping)}")
# 打印信号股票的映射
signal_codes = ['001234', '001330', '001400', '002081', '002297', '002313', '002364', '002580', '002787', '002980', '003018', '003041', '600103', '600156', '600234', '600330', '600396', '600683', '600961', '603026', '603031', '603125', '603178', '603629', '603698', '605222', '605365']
for code in signal_codes:
    print(f"{code} -> {mapping.get(code, '未知')}")
