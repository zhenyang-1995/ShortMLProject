"""
从akshare涨停池获取真实行业分类，统计板块集中度。
用于替代粗糙的"代码前3位"地区分组。
"""
import akshare as ak
import pandas as pd
from collections import Counter
from datetime import datetime, timedelta
import json, os, time

def get_zt_pool_with_sector(date_str: str):
    """获取某日的涨停池，返回 (代码, 名称, 所属行业) 列表"""
    try:
        df = ak.stock_zt_pool_em(date=date_str)
    except Exception as e:
        print(f"  [{date_str}] 获取涨停池失败: {e}")
        return []
    if df is None or df.empty:
        return []
    # 列顺序推断: 0序号,1代码,2名称,3涨跌幅,4最新价,5成交额,6流通市值,7总市值,8换手率,9封板资金,10首次封板时间,11最后封板时间,12炸板次数,13涨停统计,14连板数,15所属行业
    records = []
    for row in df.itertuples(index=False):
        code = str(row[1]).strip()
        name = str(row[2]).strip()
        sector = str(row[15]).strip() if len(row) > 15 else "未知"
        records.append((code, name, sector))
    return records

def analyze_sector_concentration(dates: list, min_count: int = 4):
    """分析多日涨停池中板块集中度"""
    results = []
    for date_str in dates:
        records = get_zt_pool_with_sector(date_str)
        if not records:
            continue
        sector_counter = Counter([r[2] for r in records])
        hot_sectors = {s: c for s, c in sector_counter.items() if c >= min_count}
        results.append({
            "date": date_str,
            "total_zt": len(records),
            "hot_sectors": hot_sectors,
            "sector_dist": dict(sector_counter.most_common(10))
        })
        print(f"[{date_str}] 涨停{len(records)}只, 集中板块({min_count}+): {hot_sectors}")
        time.sleep(0.5)
    return results

if __name__ == "__main__":
    # 测试最近5个交易日
    dates = ['20260424', '20260425', '20260428', '20260429']
    results = analyze_sector_concentration(dates, min_count=4)
    
    # 保存结果
    out_path = "data/cache/sector_concentration_zt.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到 {out_path}")
