"""
Stock Code Filter - 股票代码白名单过滤

过滤规则：
1. 只保留A股（排除可转债、逆回购、指数、基金等）
2. 排除ST/*ST股（需要名称数据，当前通过代码特征辅助判断）
3. 支持多市场：sh/sz/bj
"""

import re
from typing import List, Tuple


class StockCodeFilter:
    """股票代码过滤器"""
    
    # 各市场有效的A股代码前缀（排除科创板688和创业板300）
    VALID_PREFIXES = {
        'sh': ['600', '601', '603', '605'],
        'sz': ['000', '001', '002', '003'],
        'bj': ['430', '831', '835', '836', '870', '871', '872'],
    }
    
    # 排除的前缀（可转债、逆回购、指数等）
    EXCLUDE_PREFIXES = {
        'sh': ['010', '019', '100', '104', '105', '106', '107', '11', '12', '20', '50', '51', '88', '90', '99'],
        'sz': ['08', '09', '10', '11', '12', '13', '15', '16', '17', '18', '20', '30', '39'],
        'bj': ['43', '83', '87', '88', '89'],  # 北交所有些是创新层/基础层代码
    }
    
    # ST股代码特征（部分ST股代码无特殊前缀，需要通过名称判断）
    # 这里先通过常见ST代码特征辅助识别
    ST_PATTERNS = [
        # 一些常见的ST股代码段（历史数据，不完全准确）
    ]
    
    @classmethod
    def is_valid_stock(cls, code: str, market: str = 'sh') -> Tuple[bool, str]:
        """
        判断是否为有效的A股股票代码
        
        Args:
            code: 股票代码（纯数字，不含市场前缀）
            market: sh/sz/bj
        
        Returns:
            (is_valid, reason)
        """
        code = code.strip()
        
        # 基本格式检查
        if not code.isdigit():
            return False, f"Invalid format: {code}"
        
        # 长度检查（A股代码通常为6位）
        if len(code) != 6:
            return False, f"Invalid length: {code}"
        
        # 获取该市场的有效前缀
        valid_prefixes = cls.VALID_PREFIXES.get(market, [])
        exclude_prefixes = cls.EXCLUDE_PREFIXES.get(market, [])
        
        # 检查排除前缀
        for prefix in exclude_prefixes:
            if code.startswith(prefix):
                return False, f"Excluded prefix {prefix}: {code}"
        
        # 检查有效前缀
        is_valid_prefix = False
        for prefix in valid_prefixes:
            if code.startswith(prefix):
                is_valid_prefix = True
                break
        
        if not is_valid_prefix:
            return False, f"Invalid prefix: {code}"
        
        return True, "OK"
    
    @classmethod
    def filter_stocks(cls, code_bars_map: dict, market: str = 'sh') -> dict:
        """
        过滤股票字典
        
        Args:
            code_bars_map: {code: [bars, ...]}
            market: sh/sz/bj
        
        Returns:
            过滤后的字典
        """
        filtered = {}
        excluded = []
        
        for code, bars in code_bars_map.items():
            is_valid, reason = cls.is_valid_stock(code, market)
            if is_valid:
                filtered[code] = bars
            else:
                excluded.append((code, reason))
        
        return filtered, excluded
    
    @classmethod
    def is_likely_st(cls, code: str, bars: list) -> bool:
        """
        辅助判断是否为ST股（基于涨跌幅特征）
        
        ST股特征：
        - 涨跌停幅度为5%（主板ST）
        - 近期多次触及5%涨跌停
        
        注意：此方法为启发式判断，不完全准确。
        准确的ST判断需要股票名称数据。
        
        Args:
            code: 股票代码
            bars: 日线数据
        
        Returns:
            是否为ST股（概率判断）
        """
        if len(bars) < 10:
            return False
        
        st_signs = 0
        for i in range(1, min(20, len(bars))):
            prev_close = bars[i-1].close
            if prev_close <= 0:
                continue
            change = (bars[i].close - prev_close) / prev_close
            
            # 如果多次恰好触及5%涨跌停（而非10%），可能是ST
            if abs(change - 0.05) < 0.003 or abs(change + 0.05) < 0.003:
                st_signs += 1
            # 如果触及10%涨跌停，一定不是ST
            elif abs(change - 0.10) < 0.003 or abs(change + 0.10) < 0.003:
                return False
        
        # 如果近20日多次触及5%且从未触及10%，大概率是ST
        return st_signs >= 3
    
    @classmethod
    def filter_st_stocks(cls, code_bars_map: dict) -> dict:
        """
        过滤掉疑似ST股
        
        Args:
            code_bars_map: {code: [bars, ...]}
        
        Returns:
            过滤后的字典
        """
        filtered = {}
        excluded = []
        
        for code, bars in code_bars_map.items():
            if cls.is_likely_st(code, bars):
                excluded.append((code, "Likely ST"))
            else:
                filtered[code] = bars
        
        return filtered, excluded
