"""
股票名称解析器
从腾讯API获取股票名称并缓存
"""
import json
from pathlib import Path
from urllib.request import urlopen, Request
from typing import List, Dict


class StockNameResolver:
    """股票名称解析器"""

    CACHE_FILE = Path(r"D:\ShortMLProject\data\stock_names.json")
    BATCH_SIZE = 50  # 每次请求最多50只股票

    def __init__(self):
        self._cache: Dict[str, str] = {}
        self._load_cache()

    def _load_cache(self):
        """加载本地缓存"""
        if self.CACHE_FILE.exists():
            try:
                with open(self.CACHE_FILE, 'r', encoding='utf-8') as f:
                    self._cache = json.load(f)
            except Exception:
                self._cache = {}

    def _save_cache(self):
        """保存到本地缓存"""
        self.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(self.CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(self._cache, f, ensure_ascii=False, indent=2)

    def _fetch_from_api(self, codes: List[str]) -> Dict[str, str]:
        """从腾讯API获取股票名称"""
        results = {}
        # 分批请求
        for i in range(0, len(codes), self.BATCH_SIZE):
            batch = codes[i:i + self.BATCH_SIZE]
            # 构造腾讯API代码格式
            api_codes = []
            for code in batch:
                if code.startswith('6'):
                    api_codes.append(f'sh{code}')
                else:
                    api_codes.append(f'sz{code}')

            url = f"http://qt.gtimg.cn/q={','.join(api_codes)}"
            try:
                req = Request(url, headers={'Referer': 'https://finance.qq.com'})
                with urlopen(req, timeout=15) as resp:
                    data = resp.read().decode('gbk', errors='ignore')

                for line in data.strip().split(';'):
                    line = line.strip()
                    if not line or '="' not in line:
                        continue
                    # 解析: v_sh600000="1~浦发银行~600000~..."
                    prefix, rest = line.split('="', 1)
                    code_key = prefix.replace('v_', '')
                    code = code_key[2:]  # 去掉 sh/sz 前缀
                    parts = rest.split('~')
                    if len(parts) >= 2:
                        name = parts[1].strip()
                        if name:
                            results[code] = name
                            self._cache[code] = name
            except Exception as e:
                print(f"  [WARN] Fetch names failed: {e}")
                continue

        self._save_cache()
        return results

    def get_names(self, codes: List[str]) -> Dict[str, str]:
        """
        获取股票名称
        先查缓存，缓存 miss 的从API获取
        """
        results = {}
        missing = []

        for code in codes:
            if code in self._cache:
                results[code] = self._cache[code]
            else:
                missing.append(code)

        if missing:
            fetched = self._fetch_from_api(missing)
            results.update(fetched)

        return results

    def get_name(self, code: str) -> str:
        """获取单只股票名称"""
        names = self.get_names([code])
        return names.get(code, code)
