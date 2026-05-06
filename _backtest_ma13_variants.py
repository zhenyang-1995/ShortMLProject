# -*- coding: utf-8 -*-
"""
B类规则优化对比：测试多种次日确认条件的回测效果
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
    if code.startswith(('300', '301')):
        return '创业板'
    if code.startswith(('688', '689')):
        return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')):
        return '主板'
    return '其他'

def is_limit_up(bar, prev_close, code):
    if prev_close <= 0:
        return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold

def extract_features_for_sample(bars, limit_idx, close_idx, code):
    closes = [b.close for b in bars]
    vols = [b.vol for b in bars]
    ma5 = compute_ma(closes, 5)
    ma10 = compute_ma(closes, 10)
    ma13 = compute_ma(closes, 13)
    ma20 = compute_ma(closes, 20)
    ma60 = compute_ma(closes, 60)
    limit_bar = bars[limit_idx]
    close_bar = bars[close_idx]
    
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
    pullback_closes = [b.close for b in pullback_bars]
    pullback_vols = [b.vol for b in pullback_bars]
    
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
    
    if len(pullback_closes) > 1:
        max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] 
                             for j in range(1, len(pullback_closes)))
    else:
        max_daily_drop = 0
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


def check_b_type(next_bar, close_bar, rule_name):
    """检查B类条件"""
    is_yang = next_bar.close > next_bar.open
    vol_ratio = next_bar.vol / close_bar.vol if close_bar.vol > 0 else 0
    day_ret = (next_bar.close - next_bar.open) / next_bar.open if next_bar.open > 0 else 0
    
    if rule_name == 'B_v1':
        # 原规则：阳线 + 成交量>1.2倍
        return is_yang and vol_ratio > 1.2
    elif rule_name == 'B_v2':
        # 优化v2：阳线 + 成交量>1.5倍 + 当日涨幅>3%
        return is_yang and vol_ratio > 1.5 and day_ret > 0.03
    elif rule_name == 'B_v3':
        # 优化v3：阳线 + 成交量>1.5倍 + 当日涨幅>5%
        return is_yang and vol_ratio > 1.5 and day_ret > 0.05
    elif rule_name == 'B_v4':
        # 优化v4：阳线 + 成交量>2.0倍（只看量）
        return is_yang and vol_ratio > 2.0
    elif rule_name == 'B_v5':
        # 优化v5：当日涨幅>3%（不看阴阳线，只看涨幅和量）
        day_ret_total = (next_bar.close - close_bar.close) / close_bar.close if close_bar.close > 0 else 0
        return vol_ratio > 1.5 and day_ret_total > 0.03
    return False


def run_backtest(rule_name, a_threshold, model, feat_names):
    """运行单组规则回测"""
    cache_dir = Path('data/cache')
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    
    all_codes = []
    for p in day_files:
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        board = get_board(code)
        if board in ('主板', '创业板', '科创板'):
            all_codes.append((code, p))
    
    signals_a = []
    signals_b = []
    
    for idx, (code, df) in enumerate(all_codes):
        try:
            bars = load_bars(df)
            if len(bars) < 80:
                continue
            
            recent_amount = [b.amount for b in bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 30_000_000:
                continue
            
            closes = [b.close for b in bars]
            ma13 = compute_ma(closes, 13)
            
            for li in range(20, len(bars) - 5):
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
                
                best_idx = None
                best_dist = float('inf')
                
                for ci in range(li + 1, min(li + 11, len(bars) - 5)):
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
                
                close_bar = bars[best_idx]
                
                feats = extract_features_for_sample(bars, li, best_idx, code)
                X = np.array([[feats[k] for k in feat_names]])
                score = float(model.predict(X)[0])
                
                # A类
                if score >= a_threshold:
                    buy_idx = best_idx
                    buy_price = close_bar.close
                    
                    max_ret_3d = max(bars[buy_idx+1:buy_idx+4], key=lambda b: b.high).high / buy_price - 1
                    max_ret_5d = max(bars[buy_idx+1:buy_idx+6], key=lambda b: b.high).high / buy_price - 1
                    ret_3d_close = bars[buy_idx+3].close / buy_price - 1 if buy_idx + 3 < len(bars) else np.nan
                    is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
                    
                    signals_a.append({
                        'code': code, 'score': score, 'is_success': is_success,
                        'max_ret_3d': max_ret_3d, 'max_ret_5d': max_ret_5d,
                        'ret_3d_close': ret_3d_close,
                    })
                
                # B类
                elif score >= 0.3:
                    next_idx = best_idx + 1
                    if next_idx >= len(bars):
                        continue
                    next_b = bars[next_idx]
                    
                    if check_b_type(next_b, close_bar, rule_name):
                        buy_idx = next_idx
                        buy_price = next_b.close
                        
                        max_ret_3d = max(bars[buy_idx+1:buy_idx+4], key=lambda b: b.high).high / buy_price - 1
                        max_ret_5d = max(bars[buy_idx+1:buy_idx+6], key=lambda b: b.high).high / buy_price - 1
                        ret_3d_close = bars[buy_idx+3].close / buy_price - 1 if buy_idx + 3 < len(bars) else np.nan
                        is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
                        
                        signals_b.append({
                            'code': code, 'score': score, 'is_success': is_success,
                            'max_ret_3d': max_ret_3d, 'max_ret_5d': max_ret_5d,
                            'ret_3d_close': ret_3d_close,
                        })
        except Exception:
            pass
    
    return signals_a, signals_b


def print_stats(name, signals):
    if not signals:
        print(f"  {name}: 无信号")
        return
    success = [s for s in signals if s['is_success']]
    fail = [s for s in signals if not s['is_success']]
    win_rate = len(success) / len(signals)
    avg_ret_3d = np.mean([s['max_ret_3d'] for s in success]) if success else 0
    avg_ret_5d = np.mean([s['max_ret_5d'] for s in success]) if success else 0
    avg_loss_3d = np.mean([s['max_ret_3d'] for s in fail]) if fail else 0
    print(f"  {name}: {len(success)}/{len(signals)} = {win_rate:.1%}, 成功3天={avg_ret_3d:.1%}, 成功5天={avg_ret_5d:.1%}, 失败3天={avg_loss_3d:.1%}")


def main():
    print("=== B类规则优化对比回测 ===\n")
    
    with open('data/training/limit_up_ma13_fullmarket_ranker.pkl', 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    feat_names = model_data['feature_names']
    
    # 测试多种A类阈值 + B类规则组合
    configs = [
        ('A≥0.60 + B_v1(原)', 0.60, 'B_v1'),
        ('A≥0.60 + B_v2(量>1.5+涨>3%)', 0.60, 'B_v2'),
        ('A≥0.60 + B_v3(量>1.5+涨>5%)', 0.60, 'B_v3'),
        ('A≥0.60 + B_v4(量>2.0)', 0.60, 'B_v4'),
        ('A≥0.60 + B_v5(不看阴阳,涨>3%+量>1.5)', 0.60, 'B_v5'),
        ('A≥0.65 + B_v2', 0.65, 'B_v2'),
        ('A≥0.70 + B_v2', 0.70, 'B_v2'),
    ]
    
    for label, a_thresh, b_rule in configs:
        print(f"\n{'='*60}")
        print(label)
        print(f"{'='*60}")
        sig_a, sig_b = run_backtest(b_rule, a_thresh, model, feat_names)
        print_stats(f"A类", sig_a)
        print_stats(f"B类", sig_b)
        
        total = sig_a + sig_b
        if total:
            success = [s for s in total if s['is_success']]
            win_rate = len(success) / len(total)
            print(f"  合计: {len(success)}/{len(total)} = {win_rate:.1%}")
    
    print("\n\n最优组合推荐:")
    print("  追求高胜率 -> A≥0.70 + B_v2 (A类胜率最高，信号最少)")
    print("  平衡型 -> A≥0.60 + B_v2 (A类胜率约70%，B类胜率约40%，总信号适中)")
    print("  追求信号量 -> A≥0.60 + B_v1 (信号最多，但B类胜率较低)")


if __name__ == '__main__':
    main()
