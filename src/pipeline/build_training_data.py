"""
Full-market training data builder

Batch generates feature vectors + labels for all valid stocks,
saves to disk for subsequent model training.
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

import pickle
import gzip
from datetime import date
from pathlib import Path
from typing import List, Dict, Optional
from collections import defaultdict

from data.tdx_parser import TDXParser
from features.stock_filter import StockCodeFilter
from models.ranker import DatasetBuilder


class TrainingDataBuilder:
    """Build training dataset from full market data"""

    def __init__(self, data_root: str = r"D:\tdx\vipdoc",
                 markets: List[str] = None,
                 output_dir: str = r"D:\ShortMLProject\data\training"):
        self.parser = TDXParser(data_root)
        self.markets = markets or ["sh"]
        self.filter = StockCodeFilter()
        self.dataset_builder = DatasetBuilder()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def scan_stocks(self) -> List[tuple]:
        """Scan all valid stocks, return (code, market) tuples"""
        codes = []
        for market in self.markets:
            for code, m, _ in self.parser.iter_all_stocks(market, "day"):
                is_valid, _ = self.filter.is_valid_stock(code, m)
                if is_valid:
                    codes.append((code, m))
        return codes

    def build(self, max_stocks: Optional[int] = None,
              batch_size: int = 50,
              use_min5: bool = False,
              end_date: Optional[date] = None) -> Dict:
        """
        Build full-market training dataset.

        Args:
            max_stocks: Max stocks to process (None = all)
            batch_size: Stocks per batch
            use_min5: Whether to load 5-min data (slow)
            end_date: Training data cutoff date (inclusive). If None, use all available data.

        Returns:
            Statistics dict
        """
        import time
        start_time = time.time()

        stock_list = self.scan_stocks()
        if max_stocks:
            stock_list = stock_list[:max_stocks]

        total_codes = len(stock_list)
        print("Building training data for %d stocks..." % total_codes, flush=True)

        all_samples = []
        failed_codes = []
        processed = 0

        for i in range(0, total_codes, batch_size):
            batch = stock_list[i:i + batch_size]
            print("Batch %d/%d (%s...)" % (i // batch_size + 1,
                  (total_codes + batch_size - 1) // batch_size,
                  batch[0][0]), flush=True)

            batch_input = []
            for code, market in batch:
                try:
                    day_bars = self.parser.read_day_bars(code, market)
                    # Truncate to end_date to prevent data leakage
                    if end_date is not None:
                        day_bars = [b for b in day_bars
                                    if (b.dt.date() if hasattr(b.dt, 'date') else b.dt) <= end_date]
                    if len(day_bars) < 60:
                        continue

                    # Skip ST stocks
                    if self.filter.is_likely_st(code, day_bars):
                        continue

                    min5_bars = None
                    if use_min5:
                        try:
                            min5_bars = self.parser.read_min5_bars(code, market)
                            if end_date is not None:
                                min5_bars = [b for b in min5_bars
                                             if (b.dt.date() if hasattr(b.dt, 'date') else b.dt) <= end_date]
                        except FileNotFoundError:
                            pass

                    batch_input.append({
                        'code': code,
                        'day_bars': day_bars,
                        'min5_bars': min5_bars,
                    })
                except Exception as e:
                    failed_codes.append((code, str(e)))

            if batch_input:
                samples = self.dataset_builder.build(batch_input)
                all_samples.extend(samples)

            processed += len(batch)

        elapsed = time.time() - start_time
        print("Processed in %.1fs (%.0f stocks/sec)" % (elapsed, processed / elapsed), flush=True)

        # Save
        output_path = self.output_dir / "training_samples.pkl.gz"
        with gzip.open(output_path, 'wb') as f:
            pickle.dump(all_samples, f)

        # Statistics
        pos = sum(1 for s in all_samples if s.label_binary == 1)

        stats = {
            'total_stocks': total_codes,
            'processed_stocks': processed - len(failed_codes),
            'failed_codes': len(failed_codes),
            'total_samples': len(all_samples),
            'positive_samples': pos,
            'positive_pct': pos / max(len(all_samples), 1) * 100,
            'output_path': str(output_path),
            'elapsed_sec': elapsed,
        }

        # Save stats
        with open(self.output_dir / "stats.txt", 'w') as f:
            for k, v in stats.items():
                f.write("%s: %s\n" % (k, v))

        print("\n" + "=" * 60)
        print("Training data build complete")
        print("  Stocks: %d | Samples: %d | Pos: %.1f%%" % (
            stats['processed_stocks'], stats['total_samples'], stats['positive_pct']))
        print("  Saved to: %s" % output_path)
        print("=" * 60)

        return stats


if __name__ == "__main__":
    builder = TrainingDataBuilder()
    # Process all 2310 SH stocks (takes ~30-60 min)
    # Use max_stocks=100 for quick test
    stats = builder.build(max_stocks=200)
