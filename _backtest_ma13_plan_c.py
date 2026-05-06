# -*- coding: utf-8 -*-
"""
方案C详细回测：
- A类(score≥0.60)：次日开盘直接买入
- B类(0.30≤score<0.60)：次日盘中放量追入

分析不同追入条件的价格、量能阈值
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')
from data.tdx_parser import Bar

def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)

def compute_ma(closes, window):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma

def get_board(code):
    if code.startswith(('300', '301')): return '创业板'
    if code.startswith(('688', '689')): return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')): return '主板'
    return '其他'

def is_limit_up(bar, prev_close, code):
    if prev_close <= 0: return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13: return False
    return ret >= threshold

def extract_features_for_sample(bars, limit_idx, close_idx, code):
    closes = [b.close for b in bars]
    vols = [b.vol for b in bars]
    ma5 = compute_ma(closes, 5); ma10 = compute_ma(closes, 10); ma13 = compute_ma(closes, 13)
    ma20 = compute_ma(closes, 20); ma60 = compute_ma(closes, 60)
    limit_bar = bars[limit_idx]; close_bar = bars[close_idx]
    
    feats = {}
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx-1].close) / bars[limit_idx-1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma13'] = limit_bar.close / ma13[limit_idx] if not np.isnan(ma13[limit_idx]) else 1.0
    feats['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
    feats['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0
    
    avg_vol_pre5 = np.mean(vols[limit_idx-5:limit_idx]) if limit_idx >= 5 else vols[limit_idx]
    feats['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    
    pullback_bars = bars[limit_idx+1:close_idx+1]
    pullback_closes = [b.close for b in pullback_bars]; pullback_vols = [b.vol for b in pullback_bars]
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
    
    if len(pullback_closes) > 1:
        max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] for j in range(1, len(pullback_closes)))
    else: max_daily_drop = 0
    feats['max_daily_drop'] = max_daily_drop
    
    yin_count = sum(1 for b in pullback_bars if b.close < b.open)
    feats['yin_ratio'] = yin_count / len(pullback_bars) if pullback_bars else 0
    
    avg_pullback_vol = np.mean(pullback_vols) if pullback_vols else limit_bar.vol
    feats['pullback_vol_ratio'] = avg_pullback_vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
    
    feats['close_vs_ma5'] = close_bar.close / ma5[close_idx] if not np.isnan(ma5[close_idx]) else 1.0
    feats['close_vs_ma10'] = close_bar.close / ma10[close_idx] if not np.isnan(ma10[close_idx]) else 1.0
    feats['close_vs_ma13'] = close_bar.close / ma13[close_idx] if not np.isnan(ma13[close_idx]) else 1.0
    feats['close_vs_ma20'] = close_bar.close / ma20[close_idx] if not np.isnan(ma20[close_idx]) else 1.0
    feats['close_vs_ma60'] = close_bar.close / ma60[close_idx] if not np.isnan(ma60[close_idx]) else 1.0
    
    feats['close_bar_body'] = (close_bar.close - close_bar.open) / close_bar.close
    feats['close_bar_amp'] = (close_bar.high - close_bar.low) / close_bar.close
    feats['close_bar_shadow_lower'] = (min(close_bar.close, close_bar.open) - close_bar.low) / close_bar.close
    feats['close_bar_shadow_upper'] = (close_bar.high - max(close_bar.close, close_bar.open)) / close_bar.close
    
    feats['close_vol_ratio'] = close_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    feats['close_vol_vs_limit'] = close_bar.vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
    feats['limit_to_close_ret'] = (close_bar.close - limit_bar.close) / limit_bar.close
    
    feats['ma5_vs_ma10'] = ma5[close_idx] / ma10[close_idx] if not np.isnan(ma5[close_idx]) and not np.isnan(ma10[close_idx]) else 1.0
    feats['ma10_vs_ma20'] = ma10[close_idx] / ma20[close_idx] if not np.isnan(ma10[close_idx]) and not np.isnan(ma20[close_idx]) else 1.0
    feats['ma20_vs_ma60'] = ma20[close_idx] / ma60[close_idx] if not np.isnan(ma20[close_idx]) and not np.isnan(ma60[close_idx]) else 1.0
    
    feats['is_cyb'] = 1.0 if code.startswith(('300', '301')) else 0.0
    feats['is_kcb'] = 1.0 if code.startswith(('688', '689')) else 0.0
    return feats


# 加载模型
with open('data/training/limit_up_ma13_fullmarket_ranker.pkl', 'rb') as f:
    model_data = pickle.load(f)
model = model_data['model']
feat_names = model_data['feature_names']

cache_dir = Path('data/cache')
day_files = list(cache_dir.glob('*_day.pkl.gz'))
all_codes = []
for p in day_files:
    code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
    board = get_board(code)
    if board in ('主板', '创业板', '科创板'):
        all_codes.append((code, p))

print(f"扫描股票数: {len(all_codes)}")

# 收集所有候选
candidates = []
for idx, (code, df) in enumerate(all_codes):
    if idx % 1000 == 0 and idx > 0:
        print(f"  已扫描 {idx} 只，找到 {len(candidates)} 个候选...")
    try:
        bars = load_bars(df)
        if len(bars) < 80: continue
        recent_amount = [b.amount for b in bars[-20:]]
        avg_amount = sum(recent_amount) / len(recent_amount)
        if avg_amount < 30_000_000: continue
        
        closes = [b.close for b in bars]
        ma13 = compute_ma(closes, 13)
        
        for li in range(20, len(bars) - 8):
            limit_bar = bars[li]
            limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
            if limit_date.year != 2026: continue
            
            prev_close = bars[li-1].close
            if not is_limit_up(limit_bar, prev_close, code): continue
            if li + 1 >= len(bars): continue
            next_bar = bars[li + 1]
            if is_limit_up(next_bar, limit_bar.close, code): continue
            
            best_idx = None; best_dist = float('inf')
            for ci in range(li + 1, min(li + 11, len(bars) - 6)):
                if np.isnan(ma13[ci]): continue
                price_vs_ma13 = closes[ci] / ma13[ci]
                if not (0.93 <= price_vs_ma13 <= 1.07): continue
                dist = abs(price_vs_ma13 - 1.0)
                if dist < best_dist:
                    best_dist = dist; best_idx = ci
            
            if best_idx is None: continue
            
            buy_idx = best_idx + 1
            if buy_idx >= len(bars):
                continue
            
            close_bar = bars[best_idx]
            buy_bar = bars[buy_idx]
            
            feats = extract_features_for_sample(bars, li, best_idx, code)
            X = np.array([[feats[k] for k in feat_names]])
            score = float(model.predict(X)[0])
            
            gap_up = (buy_bar.open - close_bar.close) / close_bar.close if close_bar.close > 0 else 0
            is_yang = buy_bar.close > buy_bar.open
            vol_ratio = buy_bar.vol / close_bar.vol if close_bar.vol > 0 else 0
            day_ret = (buy_bar.close - buy_bar.open) / buy_bar.open if buy_bar.open > 0 else 0
            
            candidates.append({
                'code': code, 'score': score,
                'close_bar': close_bar, 'buy_bar': buy_bar,
                'buy_idx': buy_idx, 'bars': bars,
                'gap_up': gap_up, 'is_yang': is_yang,
                'vol_ratio': vol_ratio, 'day_ret': day_ret,
            })
    except Exception:
        pass

print(f"\n总候选数: {len(candidates)}")

# 回测函数：次日开盘买入
def calc_return(cand):
    bars = cand['bars']; buy_idx = cand['buy_idx']; buy_price = cand['buy_bar'].open
    max_ret_3d = max(bars[buy_idx+1:buy_idx+4], key=lambda b: b.high).high / buy_price - 1
    max_ret_5d = max(bars[buy_idx+1:buy_idx+6], key=lambda b: b.high).high / buy_price - 1
    ret_3d_close = bars[buy_idx+3].close / buy_price - 1 if buy_idx + 3 < len(bars) else np.nan
    is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
    return {
        'is_success': is_success, 'max_ret_3d': max_ret_3d, 'max_ret_5d': max_ret_5d,
        'ret_3d_close': ret_3d_close, 'buy_price': buy_price,
        'code': cand['code'], 'score': cand['score'],
        'gap_up': cand['gap_up'], 'is_yang': cand['is_yang'],
        'vol_ratio': cand['vol_ratio'], 'day_ret': cand['day_ret'],
    }

# 计算所有候选的回报
print("计算回报...")
all_returns = []
for cand in candidates:
    all_returns.append(calc_return(cand))

# 分离A类和B类
a_cands = [r for r in all_returns if r['score'] >= 0.60]
b_cands = [r for r in all_returns if 0.30 <= r['score'] < 0.60]

print(f"A类候选: {len(a_cands)}, B类候选: {len(b_cands)}")

def eval_signals(signals, name=""):
    if not signals:
        return None
    n = len(signals)
    success = [s for s in signals if s['is_success']]
    fail = [s for s in signals if not s['is_success']]
    wr = len(success) / n
    
    avg_succ_3d = np.mean([s['max_ret_3d'] for s in success]) if success else 0
    avg_succ_5d = np.mean([s['max_ret_5d'] for s in success]) if success else 0
    avg_fail_3d = np.mean([s['max_ret_3d'] for s in fail]) if fail else 0
    avg_fail_5d = np.mean([s['max_ret_5d'] for s in fail]) if fail else 0
    
    return {
        'name': name, 'n': n, 'wr': wr,
        'succ_3d': avg_succ_3d, 'succ_5d': avg_succ_5d,
        'fail_3d': avg_fail_3d, 'fail_5d': avg_fail_5d,
        'signals': signals,
    }

def print_result(r):
    if r is None:
        print("  无信号")
        return
    print(f"  {r['name']}: {r['n']}sig, WR={r['wr']:.1%}, "
          f"succ3d={r['succ_3d']:.1%}/5d={r['succ_5d']:.1%}, "
          f"fail3d={r['fail_3d']:.1%}/5d={r['fail_5d']:.1%}")

# ============ A类：次日开盘直接买 ============
print("\n" + "="*70)
print("A类：次日开盘直接买入")
print("="*70)
a_result = eval_signals(a_cands, "A类 开盘买")
print_result(a_result)

# A类细分：不同高开幅度
for gap_th in [0, 0.01, 0.02, 0.03, 0.05]:
    sigs = [s for s in a_cands if s['gap_up'] >= gap_th]
    print_result(eval_signals(sigs, f"A类 高开≥{gap_th:.0%}"))

# ============ B类：不同盘中追入条件 ============
print("\n" + "="*70)
print("B类：盘中追入条件分析")
print("="*70)

# 条件组合：阳线 + 不同量比 + 不同日涨幅
print("\n--- B类：阳线 + 量比条件 ---")
for vol_th in [1.0, 1.2, 1.5, 2.0, 2.5, 3.0]:
    sigs = [s for s in b_cands if s['is_yang'] and s['vol_ratio'] >= vol_th]
    print_result(eval_signals(sigs, f"B类 阳线+量≥{vol_th:.1f}x"))

print("\n--- B类：阳线 + 量比 + 日涨幅 ---")
for vol_th in [1.2, 1.5, 2.0]:
    for ret_th in [0.02, 0.03, 0.05]:
        sigs = [s for s in b_cands if s['is_yang'] and s['vol_ratio'] >= vol_th and s['day_ret'] >= ret_th]
        print_result(eval_signals(sigs, f"B类 阳线+量≥{vol_th:.1f}x+涨≥{ret_th:.0%}"))

print("\n--- B类：高开 + 阳线 + 量比 ---")
for gap_th in [0, 0.01, 0.02, 0.03]:
    for vol_th in [1.2, 1.5, 2.0]:
        sigs = [s for s in b_cands if s['gap_up'] >= gap_th and s['is_yang'] and s['vol_ratio'] >= vol_th]
        print_result(eval_signals(sigs, f"B类 高开≥{gap_th:.0%}+阳线+量≥{vol_th:.1f}x"))

# ============ 最佳B类条件深入分析 ============
print("\n" + "="*70)
print("B类最佳条件：阳线 + 量≥1.5x + 日涨幅≥3%")
print("="*70)
best_b = [s for s in b_cands if s['is_yang'] and s['vol_ratio'] >= 1.5 and s['day_ret'] >= 0.03]
best_b_result = eval_signals(best_b, "B类最佳")
print_result(best_b_result)

if best_b:
    # 分析这些信号的次日高开分布
    gapups = [s['gap_up'] for s in best_b]
    print(f"\n  次日高开分布: 中位数={np.median(gapups):.1%}, 均值={np.mean(gapups):.1%}")
    print(f"    <0%: {sum(1 for g in gapups if g < 0)}/{len(gapups)}")
    print(f"    0-1%: {sum(1 for g in gapups if 0 <= g < 0.01)}/{len(gapups)}")
    print(f"    1-2%: {sum(1 for g in gapups if 0.01 <= g < 0.02)}/{len(gapups)}")
    print(f"    2-3%: {sum(1 for g in gapups if 0.02 <= g < 0.03)}/{len(gapups)}")
    print(f"    3-5%: {sum(1 for g in gapups if 0.03 <= g < 0.05)}/{len(gapups)}")
    print(f"    ≥5%: {sum(1 for g in gapups if g >= 0.05)}/{len(gapups)}")
    
    # 分析这些信号的实际买入成本（相对于MA13日收盘价）
    costs = []
    for s in best_b:
        # 找到对应的候选
        for c in candidates:
            if c['code'] == s['code'] and abs(c['score'] - s['score']) < 0.0001:
                close_price = c['close_bar'].close
                buy_price = c['buy_bar'].open
                costs.append((buy_price - close_price) / close_price)
                break
    if costs:
        print(f"\n  买入成本(相对MA13日收盘): 中位数={np.median(costs):.1%}, 均值={np.mean(costs):.1%}")

# ============ 方案C最终推荐 ============
print("\n" + "="*70)
print("方案C最终回测结果")
print("="*70)

# A类无条件
a_all = eval_signals(a_cands, "A类 开盘买")
# B类：阳线+量≥1.5+涨≥3%
b_best = eval_signals(best_b, "B类 追入(阳线+量≥1.5x+涨≥3%)")

print_result(a_all)
print_result(b_best)

total = a_cands + best_b
if total:
    total_result = eval_signals(total, "合计")
    print_result(total_result)
    
    # 计算期望收益
    wr = total_result['wr']
    exp = wr * total_result['succ_5d'] - (1-wr) * abs(total_result['fail_5d'])
    print(f"\n  期望5天收益: {exp:.1%}")

print("\n\n【方案C实盘操作建议】")
print("  A类(score≥0.60)：次日开盘直接买入")
print("  B类(0.30≤score<0.60)：次日盘中满足以下条件时追入")
print("    条件1：收阳线 (close > open)")
print("    条件2：成交量 ≥ MA13日成交量 × 1.5")
print("    条件3：当日涨幅 ≥ 3%")
print("  注意：以上3个条件需要到收盘才能完全确认")
print("  实际盯盘时，可在盘中放量上攻时提前追入")
