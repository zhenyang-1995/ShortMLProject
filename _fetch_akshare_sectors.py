# -*- coding: utf-8 -*-
"""
使用akshare获取板块数据和板块强度
"""
import sys, json, pickle, warnings
from pathlib import Path
from collections import defaultdict
from datetime import date, timedelta
import numpy as np

warnings.filterwarnings('ignore')
import akshare as ak

print(f"akshare version: {ak.__version__}")

# ------------------------------------------------------------------
# 1. 获取行业板块名称列表（东方财富）
# ------------------------------------------------------------------
print("\n[1/4] 获取行业板块列表...")
try:
    board_df = ak.stock_board_industry_name_em()
    print(f"行业板块数量: {len(board_df)}")
    print(board_df.head())
except Exception as e:
    print(f"获取失败: {e}")
    board_df = None

# ------------------------------------------------------------------
# 2. 获取概念板块名称列表
# ------------------------------------------------------------------
print("\n[2/4] 获取概念板块列表...")
try:
    concept_df = ak.stock_board_concept_name_em()
    print(f"概念板块数量: {len(concept_df)}")
    print(concept_df.head())
except Exception as e:
    print(f"获取失败: {e}")
    concept_df = None

# ------------------------------------------------------------------
# 3. 获取某行业板块的成分股示例
# ------------------------------------------------------------------
print("\n[3/4] 获取示例板块成分股...")
if board_df is not None and len(board_df) > 0:
    sample_board = board_df.iloc[0]['板块名称']
    print(f"示例板块: {sample_board}")
    try:
        cons_df = ak.stock_board_industry_cons_em(symbol=sample_board)
        print(f"成分股数量: {len(cons_df)}")
        print(cons_df.head())
    except Exception as e:
        print(f"获取失败: {e}")

# ------------------------------------------------------------------
# 4. 获取板块历史行情（用于计算板块强度）
# ------------------------------------------------------------------
print("\n[4/4] 获取示例板块历史行情...")
if board_df is not None and len(board_df) > 0:
    try:
        # 取前3个板块的历史行情
        for board_name in board_df['板块名称'].head(3):
            hist_df = ak.stock_board_industry_hist_em(symbol=board_name, period="日k", start_date="20260101", end_date="20260424", adjust="")
            print(f"\n{board_name}: {len(hist_df)} 条历史数据")
            if len(hist_df) > 0:
                print(hist_df.tail(3))
    except Exception as e:
        print(f"获取失败: {e}")

# ------------------------------------------------------------------
# 5. 构建板块-成分股映射表（保存到本地）
# ------------------------------------------------------------------
print("\n[5] 构建板块-成分股映射表（可能耗时较长）...")
sector_map = {}  # sector_name -> list of stock_codes

if board_df is not None:
    boards = board_df['板块名称'].tolist()
    for i, board_name in enumerate(boards):
        if i % 10 == 0:
            print(f"  已处理 {i}/{len(boards)} 个板块...")
        try:
            cons_df = ak.stock_board_industry_cons_em(symbol=board_name)
            codes = cons_df['代码'].tolist() if '代码' in cons_df.columns else []
            sector_map[board_name] = codes
        except Exception:
            continue

print(f"成功获取 {len(sector_map)} 个板块的成分股")

# 保存
with open('data/sector_map_industry.json', 'w', encoding='utf-8') as f:
    json.dump(sector_map, f, ensure_ascii=False, indent=2)
print("映射表已保存: data/sector_map_industry.json")

# ------------------------------------------------------------------
# 6. 概念板块映射
# ------------------------------------------------------------------
print("\n[6] 构建概念板块-成分股映射表...")
concept_map = {}
if concept_df is not None:
    concepts = concept_df['板块名称'].tolist()
    for i, concept_name in enumerate(concepts):
        if i % 10 == 0:
            print(f"  已处理 {i}/{len(concepts)} 个概念...")
        try:
            cons_df = ak.stock_board_concept_cons_em(symbol=concept_name)
            codes = cons_df['代码'].tolist() if '代码' in cons_df.columns else []
            concept_map[concept_name] = codes
        except Exception:
            continue

print(f"成功获取 {len(concept_map)} 个概念板块的成分股")
with open('data/sector_map_concept.json', 'w', encoding='utf-8') as f:
    json.dump(concept_map, f, ensure_ascii=False, indent=2)
print("映射表已保存: data/sector_map_concept.json")

# ------------------------------------------------------------------
# 7. 板块历史行情汇总（计算板块强度）
# ------------------------------------------------------------------
print("\n[7] 获取板块历史行情并计算板块强度...")
sector_strength = {}  # date -> {sector_name: strength}

# 定义板块强度：5日涨跌幅
for i, board_name in enumerate(boards[:50]):  # 先取前50个板块测试
    if i % 10 == 0:
        print(f"  已获取 {i}/50 个板块行情...")
    try:
        hist_df = ak.stock_board_industry_hist_em(symbol=board_name, period="日k", start_date="20260101", end_date="20260424", adjust="")
        if len(hist_df) == 0:
            continue
        # 计算5日涨幅
        hist_df['close'] = pd.to_numeric(hist_df['收盘'], errors='coerce')
        hist_df['ret5'] = hist_df['close'].pct_change(5)
        for _, row in hist_df.iterrows():
            d = str(row['日期'])
            if d not in sector_strength:
                sector_strength[d] = {}
            sector_strength[d][board_name] = {
                'ret1d': (row['收盘'] - row['开盘']) / row['开盘'] if row['开盘'] > 0 else 0,
                'ret5d': row['ret5'] if not pd.isna(row['ret5']) else 0,
                'volume': row.get('成交量', 0),
            }
    except Exception:
        continue

print(f"板块强度数据覆盖 {len(sector_strength)} 个交易日")

# 保存
with open('data/sector_strength.json', 'w', encoding='utf-8') as f:
    json.dump(sector_strength, f, ensure_ascii=False, indent=2)
print("板块强度已保存: data/sector_strength.json")

print("\n完成!")
