"""
Layer 3: Intraday Microstructure Features (5-min based)

Extracts intraday patterns from 5-minute K-lines:
- Time-of-day thrust features
- Intraday support characteristics
- Buy/sell pressure estimation
- VWAP deviation and bounce patterns
- Volatility surface (morning/afternoon)
- Limit-up quality metrics (for limit-up stocks)

All features are computed from T-day 5-min bars only (no lookahead).
"""

from dataclasses import dataclass
from datetime import datetime, time, date
from typing import List, Dict, Optional, Tuple
from statistics import mean, stdev
import math

from data.tdx_parser import Bar


@dataclass
class MicroFeatures:
    """Layer 3 microstructure feature bundle"""
    # Time-of-day thrust
    morning_thrust: float           # 09:35-10:00 cumulative return from open
    afternoon_thrust: float         # 13:05-13:30 cumulative return
    last_30min_trend: float         # 14:30-15:00 return

    # Intraday support
    close_to_high: float            # close / high (1.0 = closed at high)
    close_to_low: float             # close / low
    intraday_range: float           # (high - low) / open

    # Buy/sell pressure
    buy_pressure: float             # Estimated active buying volume
    sell_pressure: float            # Estimated active selling volume
    pressure_ratio: float           # buy / sell (>2 = buy dominated)

    # VWAP
    vwap: float                     # Volume-weighted average price
    vwap_position: float            # (close - vwap) / vwap
    vwap_deviation: float           # Std of (close - vwap) / vwap
    vwap_bounce_count: int          # Times price touched VWAP from above without breaking

    # Volatility surface
    morning_vol: float              # Std of 5-min returns 09:35-10:00
    afternoon_vol: float            # Std of 5-min returns 13:05-14:00

    # Limit-up quality (None if not limit-up)
    limit_up_minute: Optional[int]  # Minutes from 09:30 to first limit-up
    limit_style: Optional[int]      # 0=一字,1=秒板,2=快速,3=午后,4=烂板
    open_count: Optional[int]       # Times limit-up broke
    reseal_time: Optional[int]      # Minutes from 09:30 to last reseal

    # Raw dict for debugging
    raw: Dict = None


class MicrostructureExtractor:
    """Extract Layer 3 microstructure features from 5-min bars"""

    # Limit-up thresholds
    LIMIT_UP_PCT = 0.10             # 10% for normal stocks
    LIMIT_UP_PCT_ST = 0.05          # 5% for ST stocks

    def extract(self, min5_bars: List[Bar], prev_close: float,
                is_st: bool = False) -> MicroFeatures:
        """
        Extract all microstructure features for a single trading day.

        Args:
            min5_bars: 5-minute bars for T-day (48 bars), sorted by time
            prev_close: T-1 day close (for limit-up price calculation)
            is_st: Whether stock is ST (affects limit-up threshold)

        Returns:
            MicroFeatures dataclass
        """
        if not min5_bars or len(min5_bars) < 48:
            # Return zeros/None for insufficient data
            return self._empty_features()

        # Sort by time (defensive)
        bars = sorted(min5_bars, key=lambda b: b.dt)

        # Time slot classification
        morning_bars = [b for b in bars if b.dt.time() <= time(10, 0)]
        afternoon_bars = [b for b in bars if b.dt.time() >= time(13, 0)]
        last_30min = [b for b in bars if b.dt.time() >= time(14, 30)]
        afternoon_early = [b for b in bars if time(13, 0) <= b.dt.time() <= time(14, 0)]

        # 1. Time-of-day thrust features
        morning_thrust = self._calc_thrust(morning_bars)
        afternoon_thrust = self._calc_thrust(afternoon_bars)
        last_30min_trend = self._calc_thrust(last_30min)

        # 2. Intraday support
        day_high = max(b.high for b in bars)
        day_low = min(b.low for b in bars)
        day_open = bars[0].open
        day_close = bars[-1].close

        close_to_high = day_close / day_high if day_high > 0 else 1.0
        close_to_low = day_close / day_low if day_low > 0 else 1.0
        intraday_range = (day_high - day_low) / day_open if day_open > 0 else 0.0

        # 3. Buy/sell pressure (volume distribution model)
        buy_pressure, sell_pressure = self._calc_pressure(bars)
        pressure_ratio = (buy_pressure / sell_pressure
                          if sell_pressure > 0 else 999.0)

        # 4. VWAP features
        vwap, vwap_pos, vwap_dev, vwap_bounces = self._calc_vwap_features(bars)

        # 5. Volatility surface
        morning_vol = self._calc_volatility(morning_bars)
        afternoon_vol = self._calc_volatility(afternoon_early)

        # 6. Limit-up quality (if applicable)
        limit_pct = self.LIMIT_UP_PCT_ST if is_st else self.LIMIT_UP_PCT
        limit_price = prev_close * (1 + limit_pct)

        lu_minute, lu_style, open_cnt, reseal_min = self._calc_limit_up_quality(
            bars, limit_price
        )

        feat = MicroFeatures(
            morning_thrust=morning_thrust,
            afternoon_thrust=afternoon_thrust,
            last_30min_trend=last_30min_trend,
            close_to_high=close_to_high,
            close_to_low=close_to_low,
            intraday_range=intraday_range,
            buy_pressure=buy_pressure,
            sell_pressure=sell_pressure,
            pressure_ratio=pressure_ratio,
            vwap=vwap,
            vwap_position=vwap_pos,
            vwap_deviation=vwap_dev,
            vwap_bounce_count=vwap_bounces,
            morning_vol=morning_vol,
            afternoon_vol=afternoon_vol,
            limit_up_minute=lu_minute,
            limit_style=lu_style,
            open_count=open_cnt,
            reseal_time=reseal_min,
        )
        feat.raw = {
            'day_open': day_open, 'day_high': day_high,
            'day_low': day_low, 'day_close': day_close,
            'limit_price': limit_price,
        }
        return feat

    # ------------------------------------------------------------------
    # Feature sub-calculations
    # ------------------------------------------------------------------
    def _calc_thrust(self, bars: List[Bar]) -> float:
        """Cumulative return from first bar open to last bar close"""
        if not bars:
            return 0.0
        first_open = bars[0].open
        last_close = bars[-1].close
        return (last_close - first_open) / first_open if first_open > 0 else 0.0

    def _calc_pressure(self, bars: List[Bar]) -> Tuple[float, float]:
        """
        Estimate buy/sell pressure using volume distribution.
        Bull bar: buy_pressure ~ vol * (close-low)/(high-low)
        Bear bar: buy_pressure ~ vol * (high-close)/(high-low)  [inverse]
        """
        buy_p = 0.0
        sell_p = 0.0
        for b in bars:
            rng = b.high - b.low
            if rng < 1e-6:
                # Doji: split evenly
                buy_p += b.vol * 0.5
                sell_p += b.vol * 0.5
                continue

            if b.close >= b.open:
                # Bullish: buyers more active
                bp = b.vol * (b.close - b.low) / rng
            else:
                # Bearish: sellers more active
                bp = b.vol * (b.high - b.close) / rng

            buy_p += bp
            sell_p += (b.vol - bp)

        return buy_p, sell_p

    def _calc_vwap_features(self, bars: List[Bar]) -> Tuple[float, float, float, int]:
        """
        Calculate VWAP and related features.
        VWAP = sum(typical_price * volume) / sum(volume)
        typical_price = (high + low + close) / 3
        """
        total_pv = 0.0
        total_v = 0.0
        deviations = []
        bounces = 0

        for b in bars:
            tp = (b.high + b.low + b.close) / 3.0
            total_pv += tp * b.vol
            total_v += b.vol

        vwap = total_pv / total_v if total_v > 0 else bars[0].open

        # VWAP position & deviation
        for b in bars:
            tp = (b.high + b.low + b.close) / 3.0
            dev = (tp - vwap) / vwap if vwap != 0 else 0
            deviations.append(dev)

        vwap_pos = (bars[-1].close - vwap) / vwap if vwap != 0 else 0
        vwap_dev = stdev(deviations) if len(deviations) > 1 else 0.0

        # VWAP bounce count: price above vwap, dips to or below, then back above
        above = deviations[0] > 0 if deviations else False
        dipping = False
        for dev in deviations[1:]:
            if above and dev <= 0:
                dipping = True
            if dipping and dev > 0:
                bounces += 1
                dipping = False
                above = True
            if dev <= 0:
                above = False

        return vwap, vwap_pos, vwap_dev, bounces

    def _calc_volatility(self, bars: List[Bar]) -> float:
        """Standard deviation of 5-minute log returns"""
        if len(bars) < 2:
            return 0.0
        returns = []
        for i in range(1, len(bars)):
            prev_close = bars[i-1].close
            curr_close = bars[i].close
            if prev_close > 0:
                returns.append(math.log(curr_close / prev_close))
        return stdev(returns) * 100 if len(returns) > 1 else 0.0  # in percent

    def _calc_limit_up_quality(self, bars: List[Bar],
                                limit_price: float) -> Tuple[Optional[int],
                                                              Optional[int],
                                                              Optional[int],
                                                              Optional[int]]:
        """
        Analyze limit-up quality.
        Returns: (first_limit_minute, style, open_count, reseal_minute)
        """
        first_limit_min = None
        last_reseal_min = None
        open_count = 0
        is_limit = False

        for b in bars:
            bar_min = self._bar_minutes_from_930(b.dt)
            bar_limit = b.high >= limit_price * 0.999

            if bar_limit and not is_limit:
                # First touch limit-up
                if first_limit_min is None:
                    first_limit_min = bar_min
                is_limit = True
                last_reseal_min = bar_min

            if not bar_limit and is_limit:
                # Limit-up broke
                open_count += 1
                is_limit = False

            if bar_limit and is_limit:
                # Still at limit-up, update reseal
                last_reseal_min = bar_min

        if first_limit_min is None:
            return None, None, None, None

        # Classify limit style
        if first_limit_min == 0:
            style = 0  # 一字板 (first bar = 09:35, effectively at open)
        elif first_limit_min <= 5:
            style = 1  # 秒板 (within first 5 min)
        elif first_limit_min <= 30:
            style = 2  # 快速板 (morning)
        elif first_limit_min <= 120:
            style = 3  # 午后板
        else:
            style = 4  # 烂板 / late afternoon

        # Adjust style if many opens
        if open_count >= 2:
            style = 4  # 烂板

        return first_limit_min, style, open_count, last_reseal_min

    def _bar_minutes_from_930(self, dt: datetime) -> int:
        """Minutes from 09:30 to bar time"""
        t = dt.time()
        minutes = t.hour * 60 + t.minute - 570  # 570 = 9*60+30
        # Adjust for lunch break
        if t.hour >= 13:
            minutes -= 90  # 11:30-13:00 = 90 min break
        return max(0, minutes)

    def _empty_features(self) -> MicroFeatures:
        return MicroFeatures(
            morning_thrust=0.0, afternoon_thrust=0.0, last_30min_trend=0.0,
            close_to_high=1.0, close_to_low=1.0, intraday_range=0.0,
            buy_pressure=0.0, sell_pressure=0.0, pressure_ratio=1.0,
            vwap=0.0, vwap_position=0.0, vwap_deviation=0.0, vwap_bounce_count=0,
            morning_vol=0.0, afternoon_vol=0.0,
            limit_up_minute=None, limit_style=None, open_count=None, reseal_time=None,
        )


# ----------------------------------------------------------------------
# Utility: Extract features for a specific date from multi-day 5-min data
# ----------------------------------------------------------------------
def extract_for_date(min5_bars: List[Bar], target_date: date,
                     prev_close: float, is_st: bool = False) -> MicroFeatures:
    """
    Extract microstructure features for a specific date.

    Args:
        min5_bars: Multi-day 5-min bars (sorted)
        target_date: Date to analyze
        prev_close: Previous day close
        is_st: ST flag

    Returns:
        MicroFeatures
    """
    day_bars = [b for b in min5_bars if b.dt.date() == target_date]
    extractor = MicrostructureExtractor()
    return extractor.extract(day_bars, prev_close, is_st)


def extract_all_dates(min5_bars: List[Bar],
                      day_bars: List[Bar],
                      is_st_func=None) -> Dict[date, MicroFeatures]:
    """
    Extract microstructure features for all dates in min5_bars.

    Args:
        min5_bars: Multi-day 5-min bars
        day_bars: Daily bars (for prev_close lookup)
        is_st_func: Function(date)->bool to check ST status

    Returns:
        {date: MicroFeatures}
    """
    from collections import defaultdict

    # Group 5-min bars by date
    bars_by_date: Dict[date, List[Bar]] = defaultdict(list)
    for b in min5_bars:
        bars_by_date[b.dt.date()].append(b)

    # Build prev_close map from day_bars
    day_map = {b.dt.date(): b for b in day_bars}

    extractor = MicrostructureExtractor()
    result = {}

    for d in sorted(bars_by_date.keys()):
        day_5min = sorted(bars_by_date[d], key=lambda b: b.dt)
        prev_d = _prev_trading_day(d, sorted(day_map.keys()))
        prev_close = day_map[prev_d].close if prev_d and prev_d in day_map else day_5min[0].open
        is_st = is_st_func(d) if is_st_func else False
        result[d] = extractor.extract(day_5min, prev_close, is_st)

    return result


def _prev_trading_day(target: date, trading_days: List[date]) -> Optional[date]:
    """Find previous trading day"""
    for i, d in enumerate(trading_days):
        if d == target and i > 0:
            return trading_days[i - 1]
    return None
