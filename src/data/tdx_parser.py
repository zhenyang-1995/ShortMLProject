"""
通达信本地数据解析器 (基于 pytdx)

支持格式：
- 日线：.day (via TdxDailyBarReader)
- 5分钟线：.lc5 (via TdxLCMinBarReader)

注意：
- .day 的原始 volume 单位为"手"(100股)，本解析器统一转换为"股"
- .lc5 的原始 volume 单位为"股"，无需转换

数据路径格式：
    D:\tdx\vipdoc\{sh,sz,bj}\{lday,fzline}\{market}{code}.{ext}

 author: ML Stock Selection System
"""

from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Iterator
from datetime import datetime

from pytdx.reader import TdxDailyBarReader, TdxLCMinBarReader

from .cache import DataCache


@dataclass
class Bar:
    """单根K线数据"""
    dt: datetime          # 日期时间
    open: float           # 开盘价
    high: float           # 最高价
    low: float            # 最低价
    close: float          # 收盘价
    amount: float         # 成交额（元）
    vol: int              # 成交量（股）

    def __repr__(self) -> str:
        return (f"Bar({self.dt.strftime('%Y-%m-%d %H:%M')}, "
                f"O={self.open:.2f}, H={self.high:.2f}, L={self.low:.2f}, C={self.close:.2f}, "
                f"Amt={self.amount/1e8:.2f}Yi, Vol={self.vol/1e4:.0f}Wan)")


class TDXParser:
    """通达信数据解析器"""

    DATA_ROOT: Path = Path(r"D:\tdx\vipdoc")

    def __init__(self, data_root: Optional[str] = None, use_cache: bool = True):
        """
        Args:
            data_root: 通达信数据根目录，默认 D:\tdx\vipdoc
            use_cache: 是否使用数据缓存
        """
        if data_root:
            self.DATA_ROOT = Path(data_root)
        self.use_cache = use_cache
        self.cache = DataCache() if use_cache else None
        self._day_reader = TdxDailyBarReader()
        self._min5_reader = TdxLCMinBarReader()

    # ------------------------------------------------------------------
    # 日线解析
    # ------------------------------------------------------------------
    def read_day_bars(self, code: str, market: str = "sh") -> List[Bar]:
        """
        读取日线数据

        Args:
            code: 股票代码，如 "600000"
            market: 市场代码，"sh"/"sz"/"bj"

        Returns:
            日线Bar列表，按日期升序排列
        """
        filepath = self._get_filepath(code, market, "day")
        if not filepath.exists():
            raise FileNotFoundError(f"日线文件不存在: {filepath}")

        # 尝试从缓存加载
        if self.cache:
            source_mtime = filepath.stat().st_mtime
            cached = self.cache.load(market, code, "day", source_mtime)
            if cached is not None:
                return cached

        df = self._day_reader.get_df(str(filepath))
        bars = []
        for idx, row in df.iterrows():
            bars.append(Bar(
                dt=idx.to_pydatetime().replace(tzinfo=None),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                amount=float(row["amount"]),
                # .day 原始 volume 为"手"，转换为"股"
                vol=int(row["volume"] * 100),
            ))

        # 保存到缓存
        if self.cache:
            self.cache.save(bars, market, code, "day", filepath.stat().st_mtime)

        return bars

    # ------------------------------------------------------------------
    # 5分钟线解析
    # ------------------------------------------------------------------
    def read_min5_bars(self, code: str, market: str = "sh") -> List[Bar]:
        """
        读取5分钟线数据

        Args:
            code: 股票代码，如 "600000"
            market: 市场代码，"sh"/"sz"/"bj"

        Returns:
            5分钟Bar列表，按日期时间升序排列
        """
        filepath = self._get_filepath(code, market, "lc5")
        if not filepath.exists():
            raise FileNotFoundError(f"5分钟线文件不存在: {filepath}")

        # 尝试从缓存加载
        if self.cache:
            source_mtime = filepath.stat().st_mtime
            cached = self.cache.load(market, code, "min5", source_mtime)
            if cached is not None:
                return cached

        df = self._min5_reader.get_df(str(filepath))
        bars = []
        for idx, row in df.iterrows():
            bars.append(Bar(
                dt=idx.to_pydatetime().replace(tzinfo=None),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                amount=float(row["amount"]),
                # .lc5 原始 volume 已为"股"
                vol=int(row["volume"]),
            ))

        # 保存到缓存
        if self.cache:
            self.cache.save(bars, market, code, "min5", filepath.stat().st_mtime)

        return bars

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------
    def _get_filepath(self, code: str, market: str, ext: str) -> Path:
        """构造数据文件路径"""
        code = code.lower().replace(market.lower(), "")
        filename = f"{market.lower()}{code}.{ext}"

        if ext == "day":
            subdir = "lday"
        elif ext == "lc5":
            subdir = "fzline"
        else:
            raise ValueError(f"不支持的文件扩展名: {ext}")

        return self.DATA_ROOT / market.lower() / subdir / filename

    def iter_all_stocks(self, market: str = "sh", bar_type: str = "day") -> Iterator[tuple]:
        """
        遍历某市场所有股票

        Yields:
            (code, market, filepath)
        """
        ext = "day" if bar_type == "day" else "lc5"
        subdir = "lday" if bar_type == "day" else "fzline"
        folder = self.DATA_ROOT / market.lower() / subdir

        if not folder.exists():
            return

        for filepath in folder.iterdir():
            if not filepath.is_file():
                continue
            if not filepath.suffix == f".{ext}":
                continue

            code = filepath.stem.replace(market.lower(), "")
            yield code, market, filepath


# ----------------------------------------------------------------------
# K线合成：5分钟 -> 15/30/60分钟
# ----------------------------------------------------------------------
class KLineResampler:
    """K线合成器：将低频K线合成为高频K线"""

    @staticmethod
    def resample(bars: List[Bar], target_minutes: int) -> List[Bar]:
        """
        将5分钟K线合成为目标周期的K线

        Args:
            bars: 5分钟K线列表，必须按时间升序排列
            target_minutes: 目标周期（15/30/60）

        Returns:
            合成后的K线列表
        """
        if not bars:
            return []

        if target_minutes % 5 != 0:
            raise ValueError("目标周期必须是5的倍数")

        ratio = target_minutes // 5
        result = []

        for i in range(0, len(bars), ratio):
            chunk = bars[i:i + ratio]
            if not chunk:
                continue

            result.append(Bar(
                dt=chunk[0].dt,
                open=chunk[0].open,
                high=max(b.high for b in chunk),
                low=min(b.low for b in chunk),
                close=chunk[-1].close,
                amount=sum(b.amount for b in chunk),
                vol=sum(b.vol for b in chunk),
            ))

        return result


# ----------------------------------------------------------------------
# 快捷函数
# ----------------------------------------------------------------------
def read_day(code: str, market: str = "sh") -> List[Bar]:
    """快捷读取日线"""
    return TDXParser().read_day_bars(code, market)


def read_min5(code: str, market: str = "sh") -> List[Bar]:
    """快捷读取5分钟线"""
    return TDXParser().read_min5_bars(code, market)


def to_15min(bars: List[Bar]) -> List[Bar]:
    """5分钟 -> 15分钟"""
    return KLineResampler.resample(bars, 15)


def to_30min(bars: List[Bar]) -> List[Bar]:
    """5分钟 -> 30分钟"""
    return KLineResampler.resample(bars, 30)


def to_60min(bars: List[Bar]) -> List[Bar]:
    """5分钟 -> 60分钟"""
    return KLineResampler.resample(bars, 60)
