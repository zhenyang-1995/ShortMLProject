"""
Technical Indicators: MACD, RSI, EMA
"""
from typing import List, Tuple
import numpy as np


def ema(series: np.ndarray, period: int) -> np.ndarray:
    """Compute Exponential Moving Average, handling leading NaNs"""
    n = len(series)
    result = np.full(n, np.nan, dtype=float)
    
    # Find first valid index
    first_valid = 0
    while first_valid < n and np.isnan(series[first_valid]):
        first_valid += 1
    
    if first_valid + period > n:
        return result  # Not enough data
    
    alpha = 2.0 / (period + 1)
    
    # Initialize EMA at first_valid + period - 1
    init_idx = first_valid + period - 1
    result[init_idx] = np.mean(series[first_valid:init_idx + 1])
    
    # Propagate
    for i in range(init_idx + 1, n):
        if np.isnan(series[i]):
            result[i] = result[i - 1]
        else:
            result[i] = alpha * series[i] + (1 - alpha) * result[i - 1]
    
    return result


def macd(close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute MACD indicator
    
    Returns:
        (macd_line, signal_line, histogram)
    """
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Compute Relative Strength Index
    
    Returns:
        rsi_values (0-100)
    """
    if len(close) < period + 1:
        return np.full(len(close), np.nan)
    
    delta = np.diff(close)
    gains = np.where(delta > 0, delta, 0)
    losses = np.where(delta < 0, -delta, 0)
    
    avg_gain = np.empty_like(close, dtype=float)
    avg_loss = np.empty_like(close, dtype=float)
    avg_gain[:period] = np.nan
    avg_loss[:period] = np.nan
    
    avg_gain[period] = np.mean(gains[:period])
    avg_loss[period] = np.mean(losses[:period])
    
    for i in range(period + 1, len(close)):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gains[i - 1]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + losses[i - 1]) / period
    
    rs = avg_gain / (avg_loss + 1e-10)
    rsi_values = 100 - (100 / (1 + rs))
    return rsi_values


def find_pivots(series: np.ndarray, window: int = 5) -> Tuple[List[int], List[int]]:
    """
    Find local maxima and minima (pivot points)
    
    Args:
        series: price or indicator series
        window: minimum distance between pivots
    
    Returns:
        (peak_indices, trough_indices)
    """
    peaks = []
    troughs = []
    
    for i in range(window, len(series) - window):
        # Local maximum
        if all(series[i] >= series[i - j] for j in range(1, window + 1)) and \
           all(series[i] >= series[i + j] for j in range(1, window + 1)):
            peaks.append(i)
        
        # Local minimum
        if all(series[i] <= series[i - j] for j in range(1, window + 1)) and \
           all(series[i] <= series[i + j] for j in range(1, window + 1)):
            troughs.append(i)
    
    return peaks, troughs
