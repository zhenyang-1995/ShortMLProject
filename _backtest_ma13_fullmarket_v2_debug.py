# -*- coding: utf-8 -*-
"""
调试版回测：检查为什么没有信号
"""
import sys, gzip, pickle, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from data.tdx_parser import Bar

def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)

def is_limit_up(bar, prev_close, code):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold

def compute_ma13(closes):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(12, len(arr)):
        ma[i] = arr[i-12:i+1].mean()
    return ma

# 加载模型
with open('data/training/limit_up_ma13_fullmarket_ranker.pkl', 'rb') as f:
    model_data = pickle.load(f)
model = model_data['model']
feat_names = model_data['feature_names']

# 测试3只股票
test_codes = ['sh_600156', 'sz_000001', 'sh_600010']

count_candidates = 0
count_score_ge_03 = 0
count_score_ge_06 = 0
count_b_confirmed = 0

for tc in test_codes:
    df = Path(f'data/cache/{tc}_day.pkl.gz')
    if not df.exists():
        print(f'{tc} not found')
        continue
    
    bars = load_bars(df)
    code = tc.replace('sh_', '').replace('sz_', '')
    
    recent_amount = [b.amount for b in bars[-20:]]
    avg_amount = sum(recent_amount) / len(recent_amount)
    if avg_amount < 30_000_000:
        continue
    
    closes = [b.close for b in bars]
    ma13 = compute_ma13(closes)
    
    for li in range(20, len(bars) - 12):
        limit_bar = bars[li]
        limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
        
        if limit_date.year != 2026:
            continue
        
        prev_close = bars[li-1].close
        if not is_limit_up(limit_bar, prev_close, code):
            continue
        
        if li + 1 >= len(bars):
            continue
        next_bar = bars[li + 1]
        if is_limit_up(next_bar, limit_bar.close, code):
            continue
        
        # 找最接近MA13的回调日
        best_idx = None
        best_dist = float('inf')
        
        for ci in range(li + 1, min(li + 11, len(bars) - 8)):
            if np.isnan(ma13[ci]):
                continue
            price_vs_ma13 = closes[ci] / ma13[ci]
            if not (0.93 <= price_vs_ma13 <= 1.07):
                continue
            dist = abs(price_vs_ma13 - 1.0)
            if dist < best_dist:
                best_dist = dist
                best_idx = ci
        
        if best_idx is None:
            continue
        
        count_candidates += 1
        close_bar = bars[best_idx]
        
        # 简化的特征提取（只取需要的）
        # 由于完整特征提取代码太长，这里直接跳过模型预测，用随机分数测试
        # 实际上我们需要完整的特征提取
        
        # 先测试边界条件
        print(f'{code}: {limit_date} -> {close_bar.dt.date()} P/MA13={closes[best_idx]/ma13[best_idx]:.4f}')
        print(f'  li={li}, best_idx={best_idx}, len={len(bars)}')
        print(f'  li < len-12? {li} < {len(bars)-12} = {li < len(bars)-12}')
        print(f'  best_idx+6 < len? {best_idx+6} < {len(bars)} = {best_idx+6 < len(bars)}')
        
        if count_candidates >= 3:
            break

print(f'\nTotal candidates found: {count_candidates}')
