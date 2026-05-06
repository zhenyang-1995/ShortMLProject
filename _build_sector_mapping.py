"""
利用涨停池建立 股票代码 -> 所属行业 映射。
涨停池接口可用，且包含所属行业字段。
"""
import akshare as ak
import json, os, time
from datetime import datetime, timedelta

def get_trade_dates(start_str, end_str):
    """生成交易日列表（简化版：排除周末）"""
    dates = []
    d = datetime.strptime(start_str, '%Y%m%d')
    end = datetime.strptime(end_str, '%Y%m%d')
    while d <= end:
        if d.weekday() < 5:
            dates.append(d.strftime('%Y%m%d'))
        d += timedelta(days=1)
    return dates

dates = get_trade_dates('20260414', '20260429')
print(f"将获取 {len(dates)} 天的涨停池数据...")

mapping = {}
for date_str in dates:
    try:
        df = ak.stock_zt_pool_em(date=date_str)
        if df is None or df.empty:
            print(f"[{date_str}] 无数据")
            continue
        for row in df.itertuples(index=False):
            code = str(row[1]).strip()
            sector = str(row[15]).strip() if len(row) > 15 else "未知"
            if code and sector and sector != "未知":
                mapping[code] = sector
        print(f"[{date_str}] 获取 {len(df)} 条, 当前映射总数 {len(mapping)}")
    except Exception as e:
        print(f"[{date_str}] Error: {str(e)[:100]}")
    time.sleep(0.5)

# 保存
out_path = 'data/cache/code_to_sector_from_zt.json'
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)
print(f"\n映射已保存到 {out_path}, 共 {len(mapping)} 只")

# 检查信号覆盖度
import glob
signal_files = glob.glob('signals/signal_*.json')
all_codes = set()
for f in signal_files:
    with open(f, 'r', encoding='utf-8') as fp:
        data = json.load(fp)
    if isinstance(data, dict) and 'buy_signals' in data:
        for s in data['buy_signals']:
            all_codes.add(s['code'])

covered = [c for c in all_codes if c in mapping]
uncovered = [c for c in all_codes if c not in mapping]
print(f"\n信号股票共 {len(all_codes)} 只")
print(f"已覆盖: {len(covered)} 只")
print(f"未覆盖: {uncovered}")
