# -*- coding: utf-8 -*-
"""
综合报告生成器：合并 N字反包 + MACD底背离 + Adaptive MA 三策略信号
"""
import json
from pathlib import Path
from datetime import datetime

SIGNALS_DIR = Path('signals')


def find_latest_file(pattern, exclude=None):
    files = sorted(SIGNALS_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if exclude:
        files = [f for f in files if not exclude(f)]
    return files[0] if files else None


def parse_date_from_filename(filename, prefix):
    """从文件名提取日期"""
    stem = filename.stem
    if stem.startswith(prefix):
        return stem[len(prefix):]
    return ""


def main():
    # 查找三个策略的最新信号文件
    n_shape_file = find_latest_file('signal_n_shape_*.json')
    divergence_file = find_latest_file('signal_divergence_*.json')
    ma_file = find_latest_file('adaptive_ma_*.json')

    if not n_shape_file and not divergence_file and not ma_file:
        print("[ERROR] 未找到任何信号文件")
        return

    # 提取日期
    date_str = ""
    if n_shape_file:
        date_str = parse_date_from_filename(n_shape_file, 'signal_n_shape_')
    elif divergence_file:
        date_str = parse_date_from_filename(divergence_file, 'signal_divergence_')
    elif ma_file:
        date_str = parse_date_from_filename(ma_file, 'adaptive_ma_')

    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append(f"每日选股综合报告 - {date_str}")
    report_lines.append("=" * 80)
    report_lines.append("")

    # ===== 策略一：N字反包黄金区间 =====
    if n_shape_file:
        with open(n_shape_file, 'r', encoding='utf-8') as f:
            n_shape = json.load(f)

        risk = n_shape.get('market_risk', {})
        conc = n_shape.get('concentration', {})
        report_lines.append("【策略一】N字反包 黄金区间策略（回调低吸）")
        report_lines.append("-" * 80)
        report_lines.append(f"市场状态: {risk.get('reason', '未知')} (得分: {risk.get('market_score', 'N/A')})")
        report_lines.append(f"板块集中度: 同前缀最多={conc.get('max_prefix_count', 0)}, 同行业最多={conc.get('max_sector_count', 0)}")
        cf = n_shape.get('concentration_filter', {})
        if cf.get('min_prefix', 0) > 0 or cf.get('min_sector', 0) > 0:
            report_lines.append(f"过滤条件: 同前缀≥{cf.get('min_prefix', 0)}, 同行业≥{cf.get('min_sector', 0)}")
        report_lines.append("")

        buy_signals = n_shape.get('buy_signals', [])
        score_thresh_n = n_shape.get('score_threshold', 0.5)
        if buy_signals:
            report_lines.append(f"买入建议 (Top {len(buy_signals)})：")
            report_lines.append(f"{'排名':<4} {'代码':<8} {'总分':>6} {'仓位':>7} {'止损':>8} {'买入区间':>16} {'理由':<20}")
            report_lines.append("-" * 80)
            for i, s in enumerate(buy_signals, 1):
                zone = f"{s.get('buy_zone_low', 0):.2f}~{s.get('buy_zone_high', 0):.2f}"
                pos = f"{s.get('position_pct', 0):.1f}%"
                reason = s.get('reason', '')[:18]
                report_lines.append(f"{i:<4} {s['code']:<8} {s['score']:>6.2f} {pos:>7} {s.get('stop_loss', 0):>8.2f} {zone:>16} {reason:<20}")
        else:
            report_lines.append("买入建议: 无")
            top = n_shape.get('top_candidate')
            if top:
                gap = score_thresh_n - top['score']
                report_lines.append(f"  [INFO] 最高候选: {top['code']} 得分={top['score']:.4f}，距门槛(≥{score_thresh_n})差 {gap:.4f}")
                report_lines.append(f"{'排名':<4} {'代码':<8} {'总分':>6} {'仓位':>7} {'止损':>8} {'买入区间':>16} {'理由':<20}")
                report_lines.append("-" * 80)
                zone = f"{top.get('buy_zone_low', 0):.2f}~{top.get('buy_zone_high', 0):.2f}"
                pos = f"{top.get('position_pct', 0):.1f}%"
                reason = top.get('reason', '')[:18]
                report_lines.append(f"{'--':<4} {top['code']:<8} {top['score']:>6.2f} {pos:>7} {top.get('stop_loss', 0):>8.2f} {zone:>16} {reason:<20}")
            else:
                report_lines.append("  [INFO] 今日无N字反包信号，空仓等待")

        report_lines.append("")
    else:
        report_lines.append("【策略一】N字反包 黄金区间策略 - 信号文件未找到")
        report_lines.append("")

    # ===== 策略二：MACD底背离 =====
    if divergence_file:
        with open(divergence_file, 'r', encoding='utf-8') as f:
            div = json.load(f)

        risk = div.get('market_risk', {})
        conc = div.get('concentration', {})
        report_lines.append("【策略二】MACD底背离 策略（底部反转）")
        report_lines.append("-" * 80)
        report_lines.append(f"市场状态: {risk.get('reason', '未知')} (得分: {risk.get('market_score', 'N/A')})")
        report_lines.append(f"板块集中度: 同前缀最多={conc.get('max_prefix_count', 0)}, 同行业最多={conc.get('max_sector_count', 0)}")
        cf = div.get('concentration_filter', {})
        if cf.get('min_prefix', 0) > 0 or cf.get('min_sector', 0) > 0:
            report_lines.append(f"过滤条件: 同前缀≥{cf.get('min_prefix', 0)}, 同行业≥{cf.get('min_sector', 0)}")
        report_lines.append("")

        buy_signals = div.get('buy_signals', [])
        score_thresh_d = div.get('score_threshold', 0.5)
        if buy_signals:
            report_lines.append(f"买入建议 (Top {len(buy_signals)})：")
            report_lines.append(f"{'排名':<4} {'代码':<8} {'总分':>6} {'仓位':>7} {'止损':>8} {'买入区间':>16} {'理由':<20}")
            report_lines.append("-" * 80)
            for i, s in enumerate(buy_signals, 1):
                zone = f"{s.get('buy_zone_low', 0):.2f}~{s.get('buy_zone_high', 0):.2f}"
                pos = f"{s.get('position_pct', 0):.1f}%"
                reason = s.get('reason', '')[:18]
                report_lines.append(f"{i:<4} {s['code']:<8} {s['score']:>6.2f} {pos:>7} {s.get('stop_loss', 0):>8.2f} {zone:>16} {reason:<20}")
        else:
            report_lines.append("买入建议: 无")
            top = div.get('top_candidate')
            if top:
                gap = score_thresh_d - top['score']
                report_lines.append(f"  [INFO] 最高候选: {top['code']} 得分={top['score']:.4f}，距门槛(≥{score_thresh_d})差 {gap:.4f}")
                report_lines.append(f"{'排名':<4} {'代码':<8} {'总分':>6} {'仓位':>7} {'止损':>8} {'买入区间':>16} {'理由':<20}")
                report_lines.append("-" * 80)
                zone = f"{top.get('buy_zone_low', 0):.2f}~{top.get('buy_zone_high', 0):.2f}"
                pos = f"{top.get('position_pct', 0):.1f}%"
                reason = top.get('reason', '')[:18]
                report_lines.append(f"{'--':<4} {top['code']:<8} {top['score']:>6.2f} {pos:>7} {top.get('stop_loss', 0):>8.2f} {zone:>16} {reason:<20}")
            else:
                report_lines.append("  [INFO] 今日无MACD底背离信号，空仓等待")

        report_lines.append("")
    else:
        report_lines.append("【策略二】MACD底背离 策略 - 信号文件未找到")
        report_lines.append("")

    # ===== 策略三：自适应均线回踩 =====
    if ma_file:
        with open(ma_file, 'r', encoding='utf-8') as f:
            ma_data = json.load(f)

        signals = ma_data.get('signals', [])
        cfg = ma_data.get('config', {})
        ma_window = cfg.get('ma_window', 'N/A')
        score_thresh = cfg.get('score_threshold', 'N/A')

        report_lines.append(f"【策略三】自适应均线回踩策略 (MA{ma_window} TOP {cfg.get('top_n', 2)})")
        report_lines.append("-" * 80)
        report_lines.append(f"扫描日期: {ma_data.get('scan_date', date_str)}")
        report_lines.append(f"动态配置: MA{ma_window} + score>={score_thresh}")
        report_lines.append(f"回测参考: 胜率~85-100%, 期望收益+20~28%")
        report_lines.append("")

        report_lines.append(f"信号列表 (score>={score_thresh}) | 共 {len(signals)} 只 | 次日开盘直接买入")
        report_lines.append(f"{'代码':<10}{'板块':<8}{'评分':<8}{'涨停日':<12}{'回踩日':<12}{'回拉天数':<8}{'回撤深度':<10}{'价/MA':<10}")
        report_lines.append("-" * 80)
        for s in signals:
            report_lines.append(
                f"{s['code']:<10}{s['board']:<8}{s['score']:<8.4f}{s['limit_date']:<12}{s['ma_date']:<12}"
                f"{s['pullback_days']:<8}{s['pullback_depth']:<10.1f}%{s['price_vs_ma']:<10.4f}"
            )
        if not signals:
            report_lines.append("  (今日无信号)")
            top = ma_data.get('top_candidate')
            if top:
                gap = score_thresh - top['score']
                report_lines.append(f"  [INFO] 最高候选: {top['code']} 得分={top['score']:.4f}，距门槛(≥{score_thresh})差 {gap:.4f}")
                report_lines.append(f"{'代码':<10}{'板块':<8}{'评分':<8}{'涨停日':<12}{'回踩日':<12}{'回拉天数':<8}{'回撤深度':<10}{'价/MA':<10}")
                report_lines.append("-" * 80)
                report_lines.append(
                    f"{top['code']:<10}{top['board']:<8}{top['score']:<8.4f}{top['limit_date']:<12}{top['ma_date']:<12}"
                    f"{top['pullback_days']:<8}{top['pullback_depth']:<10.1f}%{top['price_vs_ma']:<10.4f}"
                )

        report_lines.append("")
    else:
        report_lines.append("【策略三】自适应均线回踩策略 - 信号文件未找到")
        report_lines.append("")

    # ===== 综合建议 =====
    report_lines.append("=" * 80)
    report_lines.append("综合操作建议")
    report_lines.append("=" * 80)
    report_lines.append("")

    active_strategies = []
    if n_shape_file:
        active_strategies.append("N字反包")
    if divergence_file:
        active_strategies.append("MACD底背离")
    if ma_file:
        active_strategies.append("Adaptive MA")

    report_lines.append(f"今日活跃策略: {', '.join(active_strategies) if active_strategies else '无'}")
    report_lines.append("")

    report_lines.append("方案A - 只做N字反包 (回调低吸，信号稀疏)：")
    report_lines.append("  同前缀≥4过滤后胜率50%，3天+7~10%，但经常空仓")
    report_lines.append("")

    report_lines.append("方案B - 只做MACD底背离 (底部反转，胜率最高)：")
    report_lines.append("  日线级别胜率76%，3天+2.26%，信号密度中等")
    report_lines.append("")

    report_lines.append("方案C - 只做Adaptive MA (胜率最高)：")
    report_lines.append("  MA动态优选TOP 2，次日开盘直接买入，胜率~85-100%")
    report_lines.append("")

    if len(active_strategies) >= 2:
        report_lines.append("方案D - 多策略并行 (推荐)：")
        report_lines.append("  优先底背离和Adaptive MA，N字反包作为补充")
        report_lines.append("  注意：避免同一只股票被多个策略重复选中")
        report_lines.append("")

    report_lines.append("=" * 80)

    # 保存报告
    report_text = "\n".join(report_lines)
    report_file = SIGNALS_DIR / f"combined_{date_str}.txt"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(report_text)
    print(f"\n[SAVE] 综合报告已保存: {report_file}")


if __name__ == '__main__':
    main()
