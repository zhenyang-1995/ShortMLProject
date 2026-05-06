# -*- coding: utf-8 -*-
"""
全市场回测：涨停回调MA13模式（修正版 + 次日确认机制）
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from datetime import date, datetime
import numpy as np

warnings.filterwarnings('ignore')
sys.path.insert(0, 'src')


def load_bars(path):
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def get_limit_up_threshold(code):
    if code.startswith(('300', '301', '688', '689')):
        return 0.19
    return 0.095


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
    threshold = get_limit_up_threshold(code)
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold


def compute_ma(closes, window):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma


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


def scan_and_backtest(day_bars, code, model, feat_names):
    if len(day_bars) < 80:
        return []
    
    closes = [b.close for b in day_bars]
    ma13 = compute_ma13(closes)
    
    signals = []
    
    for li in range(20, len(day_bars) - 5):
        limit_bar = day_bars[li]
        limit_date = limit_bar.dt.date() if hasattr(limit_bar.dt, 'date') else limit_bar.dt
        
        if limit_date.year != 2026:
            continue
        
        prev_close = day_bars[li-1].close
        if not is_limit_up(limit_bar, prev_close, code):
            continue
        
        if li + 1 >= len(day_bars):
            continue
        next_bar = day_bars[li + 1]
        if is_limit_up(next_bar, limit_bar.close, code):
            continue
        
        # 找最接近MA13的回调日
        best_idx = None
        best_dist = float('inf')
        
        for ci in range(li + 1, min(li + 11, len(day_bars) - 8)):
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
        
        close_bar = day_bars[best_idx]
        close_date = close_bar.dt.date() if hasattr(close_bar.dt, 'date') else close_bar.dt
        
        # 提取特征 + 模型打分
        feats = extract_features_for_sample(day_bars, li, best_idx, code)
        X = np.array([[feats[k] for k in feat_names]])
        score = float(model.predict(X)[0])
        
        # === 修正规则：次日确认机制 ===
        buy_idx = None
        buy_type = None
        buy_price = None
        
        if score >= 0.6:
            # A类：当日直接买入（MA13日收盘）
            buy_idx = best_idx
            buy_type = 'A'
            buy_price = close_bar.close
        elif score >= 0.3:
            # B类：需次日确认——次日放量阳线
            next_idx = best_idx + 1
            if next_idx < len(day_bars):
                next_b = day_bars[next_idx]
                is_yang = next_b.close > next_b.open
                vol_increase = next_b.vol > close_bar.vol * 1.2 if close_bar.vol > 0 else False
                if is_yang and vol_increase:
                    buy_idx = next_idx
                    buy_type = 'B'
                    buy_price = next_b.close  # 次日收盘买入
        
        if buy_idx is None:
            continue
        
        # 计算收益（从买入日起算）
        max_ret_3d = max(day_bars[buy_idx+1:buy_idx+4], key=lambda b: b.high).high / buy_price - 1
        max_ret_5d = max(day_bars[buy_idx+1:buy_idx+6], key=lambda b: b.high).high / buy_price - 1
        
        ret_3d_close = day_bars[buy_idx+3].close / buy_price - 1 if buy_idx + 3 < len(day_bars) else np.nan
        ret_5d_close = day_bars[buy_idx+5].close / buy_price - 1 if buy_idx + 5 < len(day_bars) else np.nan
        
        is_success = (max_ret_5d >= 0.10) and (ret_3d_close >= 0.03)
        
        pullback_low = min(b.low for b in day_bars[li+1:best_idx+1])
        pullback_depth = (pullback_low - limit_bar.close) / limit_bar.close
        
        signals.append({
            'code': code,
            'board': get_board(code),
            'limit_date': str(limit_date),
            'close_date': str(close_date),
            'buy_date': str(day_bars[buy_idx].dt.date() if hasattr(day_bars[buy_idx].dt, 'date') else day_bars[buy_idx].dt),
            'buy_type': buy_type,
            'score': round(score, 4),
            'price_vs_ma13': round(feats['close_vs_ma13'], 4),
            'pullback_depth': round(pullback_depth, 4),
            'pullback_days': best_idx - li,
            'buy_price': round(buy_price, 2),
            'max_ret_3d': round(max_ret_3d, 4),
            'max_ret_5d': round(max_ret_5d, 4),
            'ret_3d_close': round(ret_3d_close, 4) if not np.isnan(ret_3d_close) else None,
            'ret_5d_close': round(ret_5d_close, 4) if not np.isnan(ret_5d_close) else None,
            'is_success': is_success,
        })
    
    return signals


def main():
    print("=== 修正版回测：涨停回调MA13 + 次日确认机制 ===\n")
    
    # 加载模型
    with open('data/training/limit_up_ma13_fullmarket_ranker.pkl', 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['model']
    feat_names = model_data['feature_names']
    print(f"已加载模型，特征数: {len(feat_names)}")
    
    cache_dir = Path('data/cache')
    day_files = list(cache_dir.glob('*_day.pkl.gz'))
    
    all_codes = []
    for p in day_files:
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        board = get_board(code)
        if board in ('主板', '创业板', '科创板'):
            all_codes.append((code, p))
    
    print(f"扫描股票数: {len(all_codes)}\n")
    
    all_signals = []
    debug_count = 0
    for idx, (code, df) in enumerate(all_codes):
        if idx % 500 == 0 and idx > 0:
            print(f"  已扫描 {idx}/{len(all_codes)}，找到 {len(all_signals)} 个信号...")
        
        try:
            bars = load_bars(df)
            if len(bars) < 80:
                continue
            
            recent_amount = [b.amount for b in bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 30_000_000:
                continue
            
            signals = scan_and_backtest(bars, code, model, feat_names)
            all_signals.extend(signals)
            
            # Debug: print first few signals
            if len(signals) > 0 and debug_count < 5:
                for s in signals[:2]:
                    print(f"  DEBUG SIGNAL: {s['code']} {s['limit_date']} -> {s['buy_date']} type={s['buy_type']} score={s['score']}")
                debug_count += len(signals)
        except Exception as e:
            pass
    
    print(f"\n{'='*60}")
    print(f"总信号数: {len(all_signals)}")
    
    # 按买入类型统计
    type_a = [s for s in all_signals if s['buy_type'] == 'A']
    type_b = [s for s in all_signals if s['buy_type'] == 'B']
    
    print(f"A类（score≥0.6，当日买入）: {len(type_a)}")
    print(f"B类（0.3≤score<0.6，次日确认买入）: {len(type_b)}")
    
    # 总体统计
    success = [s for s in all_signals if s['is_success']]
    fail = [s for s in all_signals if not s['is_success']]
    print(f"\n总成功: {len(success)} / {len(all_signals)} = {len(success)/len(all_signals):.1%}" if all_signals else "N/A")
    
    if success:
        print(f"成功样本平均收益: 3天最高={np.mean([s['max_ret_3d'] for s in success]):.2%}, 5天最高={np.mean([s['max_ret_5d'] for s in success]):.2%}")
    if fail:
        print(f"失败样本平均收益: 3天最高={np.mean([s['max_ret_3d'] for s in fail]):.2%}, 5天最高={np.mean([s['max_ret_5d'] for s in fail]):.2%}")
    
    # A类统计
    print(f"\n{'='*60}")
    print("A类信号统计（score≥0.6，当日买入）")
    print(f"{'='*60}")
    if type_a:
        a_success = [s for s in type_a if s['is_success']]
        print(f"信号数: {len(type_a)}, 成功: {len(a_success)}, 胜率: {len(a_success)/len(type_a):.1%}")
        if a_success:
            print(f"成功平均: 3天最高={np.mean([s['max_ret_3d'] for s in a_success]):.2%}, 5天最高={np.mean([s['max_ret_5d'] for s in a_success]):.2%}")
    
    # B类统计
    print(f"\n{'='*60}")
    print("B类信号统计（0.3≤score<0.6，次日确认买入）")
    print(f"{'='*60}")
    if type_b:
        b_success = [s for s in type_b if s['is_success']]
        print(f"信号数: {len(type_b)}, 成功: {len(b_success)}, 胜率: {len(b_success)/len(type_b):.1%}" if type_b else "无信号")
        if b_success:
            print(f"成功平均: 3天最高={np.mean([s['max_ret_3d'] for s in b_success]):.2%}, 5天最高={np.mean([s['max_ret_5d'] for s in b_success]):.2%}")
    
    # 华升股份检查
    print(f"\n{'='*60}")
    print("华升股份 600156 检查")
    print(f"{'='*60}")
    for s in all_signals:
        if s['code'] == '600156':
            print(f"  {s['limit_date']} -> MA13日:{s['close_date']} -> 买入日:{s['buy_date']} type={s['buy_type']} score={s['score']}")
            print(f"    buy_price={s['buy_price']}, 3天最高={s['max_ret_3d']:.2%}, 5天最高={s['max_ret_5d']:.2%}, success={s['is_success']}")
    
    # 保存结果
    output = {
        'total': len(all_signals),
        'type_a': len(type_a),
        'type_b': len(type_b),
        'success_a': len([s for s in type_a if s['is_success']]),
        'success_b': len([s for s in type_b if s['is_success']]),
        'signals': all_signals,
    }
    with open('ma13_backtest_v2_results.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到: ma13_backtest_v2_results.json")


if __name__ == '__main__':
    main()
