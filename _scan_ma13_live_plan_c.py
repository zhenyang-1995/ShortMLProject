# -*- coding: utf-8 -*-
"""
方案C 实盘扫描脚本
- T日收盘后运行
- 输出：A类（次日开盘直接买入）+ B类（次日盘中盯盘追入）

B类盯盘建议：
  由于B类大多是低开/平开后放量拉升，建议设置价格条件单：
  触发价 = MA13日收盘价 × 1.02（涨2%触发）
  同时观察量能，若早盘30分钟量 > 昨日同时段 × 1.5，可追入
"""
import sys, gzip, pickle, json, warnings
from pathlib import Path
from datetime import datetime, timedelta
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
    feats['pullback_days'] = close_idx - limit_idx
    feats['pullback_depth'] = (min(b.low for b in pullback_bars) - limit_bar.close) / limit_bar.close
    
    pullback_closes = [b.close for b in pullback_bars]
    if len(pullback_closes) > 1:
        max_daily_drop = min((pullback_closes[j] - pullback_closes[j-1]) / pullback_closes[j-1] for j in range(1, len(pullback_closes)))
    else: max_daily_drop = 0
    feats['max_daily_drop'] = max_daily_drop
    
    yin_count = sum(1 for b in pullback_bars if b.close < b.open)
    feats['yin_ratio'] = yin_count / len(pullback_bars) if pullback_bars else 0
    
    pullback_vols = [b.vol for b in pullback_bars]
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


def main():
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
            all_codes.append((code, p, board))
    
    print(f"扫描股票数: {len(all_codes)}")
    
    # 使用数据最新日期作为扫描基准（而非系统日期，避免周末/节假日问题）
    # 从第一只股票获取最新日期
    sample_bars = load_bars(all_codes[0][1])
    today = sample_bars[-1].dt.date() if hasattr(sample_bars[-1].dt, 'date') else sample_bars[-1].dt
    
    a_signals = []   # A类：次日开盘直接买
    b_signals = []   # B类：次日盘中盯盘追入
    
    for idx, (code, df, board) in enumerate(all_codes):
        if idx % 1000 == 0 and idx > 0:
            print(f"  已扫描 {idx} 只，A={len(a_signals)} B={len(b_signals)}...")
        try:
            bars = load_bars(df)
            if len(bars) < 80: continue
            
            # 流动性过滤：最近20日平均成交额
            recent_amount = [b.amount for b in bars[-20:]]
            avg_amount = sum(recent_amount) / len(recent_amount)
            if avg_amount < 30_000_000: continue
            
            closes = [b.close for b in bars]
            ma13 = compute_ma(closes, 13)
            
            # 找最近3天内是否有MA13日信号（即T日、T-1日、T-2日是MA13日）
            # MA13日的次日（买入日）需要在今天或之前，但未来数据不需要
            # 我们只找MA13日就是今天的信号
            
            # 今天对应的bar是最后一个
            today_bar = bars[-1]
            today_idx = len(bars) - 1
            today_date = today_bar.dt.date() if hasattr(today_bar.dt, 'date') else today_bar.dt
            
            # 往前找最近的limit-up
            for li in range(today_idx - 1, max(19, today_idx - 15), -1):
                if li < 1: continue
                limit_bar = bars[li]
                prev_close = bars[li-1].close
                if not is_limit_up(limit_bar, prev_close, code): continue
                
                # limit-up后一天不能也是涨停
                if li + 1 < len(bars):
                    if is_limit_up(bars[li+1], limit_bar.close, code): continue
                
                # 检查今天是否是MA13日（即今天收盘价接近MA13）
                if np.isnan(ma13[today_idx]): continue
                price_vs_ma13 = closes[today_idx] / ma13[today_idx]
                if not (0.93 <= price_vs_ma13 <= 1.07): continue
                
                # 检查今天是否是距离涨停最近的MA13日
                best_idx = None; best_dist = float('inf')
                for ci in range(li + 1, min(li + 11, len(bars))):
                    if np.isnan(ma13[ci]): continue
                    dist = abs(closes[ci] / ma13[ci] - 1.0)
                    if dist < best_dist and 0.93 <= closes[ci] / ma13[ci] <= 1.07:
                        best_dist = dist; best_idx = ci
                
                if best_idx != today_idx:
                    continue  # 今天不是最佳MA13日
                
                # 提取特征并预测
                feats = extract_features_for_sample(bars, li, today_idx, code)
                X = np.array([[feats[k] for k in feat_names]])
                score = float(model.predict(X)[0])
                
                close_price = bars[today_idx].close
                close_vol = bars[today_idx].vol
                limit_price = bars[li].close
                limit_date = bars[li].dt.date() if hasattr(bars[li].dt, 'date') else bars[li].dt
                
                signal = {
                    'code': code,
                    'board': board,
                    'score': round(score, 4),
                    'limit_date': str(limit_date),
                    'limit_price': round(limit_price, 2),
                    'ma13_date': str(today_date),
                    'ma13_price': round(close_price, 2),
                    'price_vs_ma13': round(price_vs_ma13, 4),
                    'pullback_days': today_idx - li,
                    'pullback_depth': round((min(b.low for b in bars[li+1:today_idx+1]) - limit_price) / limit_price * 100, 2),
                    'close_bar_amp': round(feats['close_bar_amp'] * 100, 2),
                    'close_vol': int(close_vol),
                    'trigger_price_1pct': round(close_price * 1.01, 2),  # 涨1%触发
                    'trigger_price_2pct': round(close_price * 1.02, 2),  # 涨2%触发
                    'trigger_price_3pct': round(close_price * 1.03, 2),  # 涨3%触发
                    'vol_threshold_1_2x': int(close_vol * 1.2),         # 量1.2倍
                    'vol_threshold_1_5x': int(close_vol * 1.5),         # 量1.5倍
                    'vol_threshold_2_0x': int(close_vol * 2.0),         # 量2.0倍
                }
                
                if score >= 0.65:
                    a_signals.append(signal)
                # B类已取消（回测显示加入B类反而拉低整体期望）
                
                break  # 只取最近的一个limit-up
                
        except Exception as e:
            pass
    
    # 按score排序
    a_signals.sort(key=lambda x: x['score'], reverse=True)
    
    # A类只保留TOP 2
    a_signals = a_signals[:2]
    
    # 输出报告
    print("\n" + "="*80)
    print(f"MA13涨停回拉策略 - 方案C 实盘扫描报告")
    print(f"扫描日期: {today}")
    print(f"模型: limit_up_ma13_fullmarket_ranker.pkl")
    print("="*80)
    
    # A类信号
    print(f"\n【A类信号】score ≥ 0.65, TOP 2 | 共 {len(a_signals)} 只 | 次日开盘直接买入")
    print("-"*80)
    print(f"{'代码':<10}{'板块':<8}{'评分':<8}{'涨停日':<12}{'MA13日':<12}{'回拉天数':<8}{'回撤深度':<10}{'价/MA13':<10}")
    print("-"*80)
    for s in a_signals:
        print(f"{s['code']:<10}{s['board']:<8}{s['score']:<8.4f}{s['limit_date']:<12}{s['ma13_date']:<12}"
              f"{s['pullback_days']:<8}{s['pullback_depth']:<10.1f}%{s['price_vs_ma13']:<10.4f}")
    
    if not a_signals:
        print("  (今日无A类信号)")
    
    print(f"\n【策略说明】")
    print("="*80)
    print("只做A类TOP 2（score≥0.65），B类已取消")
    print("回测参考: A类TOP 2 → 胜率85.7%, 期望收益+20.8%")
    print("操作: 次日开盘直接买入，不设条件单")
    
    # 保存JSON
    output = {
        'scan_date': str(today),
        'a_signals': a_signals,
        'b_signals': [],
    }
    output_file = f'signals/plan_c_{today}.json'
    Path('signals').mkdir(exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n信号已保存: {output_file}")


if __name__ == '__main__':
    main()
