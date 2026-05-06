"""
自适应均线回踩策略 - 实盘扫描器 v2
读取滚动优化器的最优配置，扫描当日回踩信号
修复: sys.path, model dict unpacking, vol attr, compute_ma, extract_features
"""

import sys, os, json, pickle, warnings
from pathlib import Path
warnings.filterwarnings('ignore')

# 必须加这个路径，否则 pickle 加载 Bar 对象会报 ModuleNotFoundError
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import numpy as np
from datetime import date


FEAT_NAMES = [
    'limit_ret', 'limit_vs_ma5', 'limit_vs_ma10', 'limit_vs_ma20', 'limit_vs_ma60',
    'limit_vol_ratio', 'pullback_days', 'pullback_depth', 'max_daily_drop', 'yin_ratio',
    'pullback_vol_ratio', 'close_vs_maX', 'limit_vs_maX', 'close_vs_ma5', 'close_vs_ma10',
    'close_vs_ma20', 'close_vs_ma60', 'close_bar_body', 'close_bar_amp',
    'close_bar_shadow_lower', 'close_bar_shadow_upper', 'close_vol_ratio',
    'close_vol_vs_limit', 'limit_to_close_ret', 'ma5_vs_ma10', 'ma10_vs_ma20',
    'ma20_vs_ma60', 'is_cyb', 'is_kcb', 'ma_window'
]


def get_board(code):
    if code.startswith(('300', '301')): return '创业板'
    if code.startswith(('688', '689')): return '科创板'
    if code.startswith(('600', '601', '603', '605', '000', '001', '002', '003')): return '主板'
    return '其他'


def load_bars(path):
    import gzip
    with gzip.open(path, 'rb') as f:
        return pickle.load(f)


def compute_ma(closes, window):
    arr = np.array(closes, dtype=float)
    ma = np.full_like(arr, np.nan)
    for i in range(window - 1, len(arr)):
        ma[i] = arr[i - window + 1:i + 1].mean()
    return ma


def is_limit_up(bar, prev_close, code):
    if prev_close <= 0: return False
    ret = (bar.close - prev_close) / prev_close
    threshold = 0.19 if code.startswith(('300', '301', '688', '689')) else 0.095
    if code.startswith(('300', '301', '688', '689')) and 0.09 <= ret < 0.13:
        return False
    return ret >= threshold


def extract_features(bars, limit_idx, close_idx, code, ma_window):
    closes = [b.close for b in bars]
    vols = [b.vol for b in bars]
    ma = compute_ma(closes, ma_window)
    ma5 = compute_ma(closes, 5)
    ma10 = compute_ma(closes, 10)
    ma20 = compute_ma(closes, 20)
    ma60 = compute_ma(closes, 60)
    limit_bar = bars[limit_idx]
    close_bar = bars[close_idx]
    
    feats = {}
    feats['limit_ret'] = (limit_bar.close - bars[limit_idx-1].close) / bars[limit_idx-1].close
    feats['limit_vs_ma5'] = limit_bar.close / ma5[limit_idx] if not np.isnan(ma5[limit_idx]) else 1.0
    feats['limit_vs_ma10'] = limit_bar.close / ma10[limit_idx] if not np.isnan(ma10[limit_idx]) else 1.0
    feats['limit_vs_ma20'] = limit_bar.close / ma20[limit_idx] if not np.isnan(ma20[limit_idx]) else 1.0
    feats['limit_vs_ma60'] = limit_bar.close / ma60[limit_idx] if not np.isnan(ma60[limit_idx]) else 1.0
    
    avg_vol_pre5 = np.mean(vols[limit_idx-5:limit_idx]) if limit_idx >= 5 else vols[limit_idx]
    feats['limit_vol_ratio'] = limit_bar.vol / avg_vol_pre5 if avg_vol_pre5 > 0 else 1.0
    
    pullback_bars = bars[limit_idx+1:close_idx+1]
    pullback_vols = [b.vol for b in pullback_bars]
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
    
    pullback_closes = [b.close for b in pullback_bars]
    if len(pullback_closes) > 1:
        max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] for j in range(1, len(pullback_closes)))
    else:
        max_daily_drop = 0
    feats['max_daily_drop'] = max_daily_drop
    
    yin_count = sum(1 for b in pullback_bars if b.close < b.open)
    feats['yin_ratio'] = yin_count / len(pullback_bars) if pullback_bars else 0
    
    avg_pullback_vol = np.mean(pullback_vols) if pullback_vols else limit_bar.vol
    feats['pullback_vol_ratio'] = avg_pullback_vol / limit_bar.vol if limit_bar.vol > 0 else 1.0
    
    feats['close_vs_maX'] = close_bar.close / ma[close_idx] if not np.isnan(ma[close_idx]) else 1.0
    feats['limit_vs_maX'] = limit_bar.close / ma[limit_idx] if not np.isnan(ma[limit_idx]) else 1.0
    feats['close_vs_ma5'] = close_bar.close / ma5[close_idx] if not np.isnan(ma5[close_idx]) else 1.0
    feats['close_vs_ma10'] = close_bar.close / ma10[close_idx] if not np.isnan(ma10[close_idx]) else 1.0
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
    feats['ma_window'] = float(ma_window)
    return feats


def main():
    # 加载配置
    config_path = 'data/training/rolling_ma_best_config.json'
    if Path(config_path).exists():
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        MA_WINDOW = config['ma_window']
        SCORE_THRESH = config['score_threshold']
        TOP_N = config['top_n']
        print(f"[CONFIG] 加载动态配置: MA{MA_WINDOW} + score>={SCORE_THRESH} + TOP{TOP_N}")
    else:
        MA_WINDOW = 10
        SCORE_THRESH = 0.70
        TOP_N = 2
        print(f"[WARNING] 配置文件不存在，使用默认: MA{MA_WINDOW} + score>={SCORE_THRESH} + TOP{TOP_N}")
    
    # 加载模型
    model_file = f'data/training/rolling_ma{MA_WINDOW}_model.pkl'
    if Path(model_file).exists():
        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)
            model = model_data['model'] if isinstance(model_data, dict) else model_data
        print(f"[MODEL] 加载MA{MA_WINDOW}模型: {model_file}")
    else:
        print(f"[ERROR] 模型不存在: {model_file}")
        return
    
    cache_dir = Path('data/cache')
    signals = []
    scanned = 0
    scan_date = date.today()
    
    for p in cache_dir.glob('*_day.pkl.gz'):
        code = p.stem.replace('_day', '').replace('sh_', '').replace('sz_', '').replace('.pkl', '')
        board = get_board(code)
        if board not in ('主板', '创业板', '科创板'): continue
        
        scanned += 1
        if scanned % 1000 == 0:
            print(f"  已扫描 {scanned} 只，找到 {len(signals)} 个候选...")
        
        try:
            bars = load_bars(p)
            if len(bars) < 80: continue
            recent_amount = sum(b.amount for b in bars[-20:]) / 20
            if recent_amount < 30_000_000: continue
            
            closes = [b.close for b in bars]
            ma = compute_ma(closes, MA_WINDOW)
            
            today_idx = len(bars) - 1
            signal_date = bars[today_idx].dt.date() if hasattr(bars[today_idx].dt, 'date') else bars[today_idx].dt
            
            # 检查今天是否在MA附近
            if np.isnan(ma[today_idx]): continue
            price_vs_ma = closes[today_idx] / ma[today_idx]
            if not (0.95 <= price_vs_ma <= 1.03): continue
            
            # 往前找最近涨停
            for li in range(today_idx - 1, max(19, today_idx - 15), -1):
                if li < 1: continue
                limit_bar = bars[li]
                prev_close = bars[li-1].close
                if not is_limit_up(limit_bar, prev_close, code): continue
                # 排除连板（次日本身是另一涨停）
                if li + 1 < len(bars) and is_limit_up(bars[li+1], limit_bar.close, code): continue
                
                # 检查今天是否是最接近MA的回踩日
                best_idx = None
                best_dist = float('inf')
                for ci in range(li + 1, min(li + 11, len(bars))):
                    if np.isnan(ma[ci]): continue
                    dist = abs(closes[ci] / ma[ci] - 1.0)
                    if dist < best_dist and 0.95 <= closes[ci] / ma[ci] <= 1.03:
                        best_dist = dist
                        best_idx = ci
                
                if best_idx != today_idx:
                    continue
                
                # 预测分数
                feats = extract_features(bars, li, today_idx, code, MA_WINDOW)
                X = np.array([[feats[k] for k in FEAT_NAMES]])
                score = float(model.predict(X)[0])
                
                limit_price = bars[li].close
                limit_date = bars[li].dt.date() if hasattr(bars[li].dt, 'date') else bars[li].dt
                
                signals.append({
                    'code': code,
                    'board': board,
                    'score': round(score, 4),
                    'limit_date': str(limit_date),
                    'limit_price': round(limit_price, 2),
                    'ma_date': str(signal_date),
                    'ma_price': round(closes[today_idx], 2),
                    'price_vs_ma': round(price_vs_ma, 4),
                    'pullback_days': today_idx - li,
                    'pullback_depth': round((min(b.low for b in bars[li+1:today_idx+1]) - limit_price) / limit_price * 100, 2),
                    'ma_window': MA_WINDOW,
                })
                
                break  # 只取最近一个涨停
                
        except Exception as e:
            pass
    
    print(f"\n扫描完成: 共 {scanned} 只股票，原始候选 {len(signals)} 个")
    
    # 分数过滤 + TOP N
    filtered = [s for s in signals if s['score'] >= SCORE_THRESH]
    filtered.sort(key=lambda x: x['score'], reverse=True)
    top_signals = filtered[:TOP_N]
    
    # 输出报告
    print("="*80)
    print(f"自适应均线回踩策略 - 实盘扫描报告")
    print(f"扫描日期: {scan_date}")
    print(f"当前配置: MA{MA_WINDOW} + score>={SCORE_THRESH} + TOP{TOP_N}")
    print("="*80)
    
    # 找出最高候选（用于空仓时提示）
    best_raw = max(signals, key=lambda x: x['score']) if signals else None

    print(f"\n【信号列表】共 {len(top_signals)} 只 | 次日开盘直接买入")
    print("-"*80)
    print(f"{'代码':<10}{'板块':<8}{'评分':<8}{'涨停日':<12}{'回踩日':<12}{'回拉天数':<8}{'回撤深度':<10}{'价/MA':<10}")
    print("-"*80)
    for s in top_signals:
        print(f"{s['code']:<10}{s['board']:<8}{s['score']:<8.4f}{s['limit_date']:<12}{s['ma_date']:<12}"
              f"{s['pullback_days']:<8}{s['pullback_depth']:<10.1f}%{s['price_vs_ma']:<10.4f}")
    if not top_signals:
        print("  (今日无信号)")
        if best_raw:
            gap = SCORE_THRESH - best_raw['score']
            print(f"  [INFO] 最高候选: {best_raw['code']} 得分={best_raw['score']:.4f}，距门槛(≥{SCORE_THRESH})差 {gap:.4f}")
    
    # 保存JSON
    output = {
        'scan_date': str(scan_date),
        'config': {'ma_window': MA_WINDOW, 'score_threshold': SCORE_THRESH, 'top_n': TOP_N},
        'signals': top_signals,
        'top_candidate': best_raw,
    }
    output_file = f'signals/adaptive_ma_{scan_date}.json'
    Path('signals').mkdir(exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n信号已保存: {output_file}")


if __name__ == '__main__':
    main()
