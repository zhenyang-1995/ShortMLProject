"""
Data Cache Layer - 避免重复读取通达信二进制文件

将原始二进制数据转换为高效的缓存格式（parquet），后续直接从缓存读取。
"""

import pickle
import gzip
from pathlib import Path
from datetime import datetime, date
from typing import List, Dict, Optional


class DataCache:
    """数据缓存管理器"""
    
    CACHE_DIR = Path(r"D:\ShortMLProject\data\cache")
    
    def __init__(self):
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    def _get_cache_path(self, market: str, code: str, bar_type: str) -> Path:
        """获取缓存文件路径"""
        return self.CACHE_DIR / f"{market}_{code}_{bar_type}.pkl.gz"
    
    def _get_meta_path(self, market: str, code: str, bar_type: str) -> Path:
        """获取元数据文件路径"""
        return self.CACHE_DIR / f"{market}_{code}_{bar_type}.meta"
    
    def load(self, market: str, code: str, bar_type: str,
             source_mtime: Optional[float] = None) -> Optional[List]:
        """
        从缓存加载数据
        
        Args:
            market: sh/sz/bj
            code: 股票代码
            bar_type: day/min5
            source_mtime: 原始文件修改时间（用于判断缓存是否过期）
        
        Returns:
            Bar列表，如果缓存不存在或过期则返回None
        """
        cache_path = self._get_cache_path(market, code, bar_type)
        meta_path = self._get_meta_path(market, code, bar_type)
        
        if not cache_path.exists() or not meta_path.exists():
            return None
        
        # 检查缓存是否过期
        if source_mtime is not None:
            try:
                with open(meta_path, 'r') as f:
                    cached_mtime = float(f.read().strip())
                if cached_mtime < source_mtime:
                    return None  # 原始文件已更新，缓存过期
            except:
                return None
        
        # 从缓存读取
        try:
            with gzip.open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return None
    
    def save(self, bars: List, market: str, code: str, bar_type: str,
             source_mtime: Optional[float] = None):
        """
        保存数据到缓存
        
        Args:
            bars: Bar列表
            market: sh/sz/bj
            code: 股票代码
            bar_type: day/min5
            source_mtime: 原始文件修改时间
        """
        cache_path = self._get_cache_path(market, code, bar_type)
        meta_path = self._get_meta_path(market, code, bar_type)
        
        with gzip.open(cache_path, 'wb') as f:
            pickle.dump(bars, f)
        
        with open(meta_path, 'w') as f:
            f.write(str(source_mtime or datetime.now().timestamp()))
    
    def clear(self):
        """清空所有缓存"""
        for f in self.CACHE_DIR.iterdir():
            if f.is_file():
                f.unlink()
    
    def get_cache_info(self) -> Dict:
        """获取缓存统计信息"""
        total_size = 0
        count = 0
        for f in self.CACHE_DIR.iterdir():
            if f.is_file() and f.suffix == '.gz':
                total_size += f.stat().st_size
                count += 1
        
        return {
            'file_count': count,
            'total_size_mb': round(total_size / (1024 * 1024), 2),
        }
