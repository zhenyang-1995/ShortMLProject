"""
LightGBM Learning-to-Rank Model

Training pipeline:
1. Generate feature vectors + labels for historical signals
2. Group by date (each day = one query)
3. Train LightGBM Lambdarank
4. Time-series cross-validation

Label scheme:
- Binary: 1 if actual_return >= +2%, else 0
- Rank: within each day, sort by actual_return and assign 0-4 quintile labels
"""

import pickle
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import warnings

import numpy as np

from data.tdx_parser import Bar
from features.feature_engine import FeatureEngine, FeatureVector
from features.label_builder import LabelBuilder, LabelResult

warnings.filterwarnings('ignore', category=UserWarning)


@dataclass
class TrainingSample:
    """Single training sample"""
    code: str
    date: date
    features: np.ndarray
    label_binary: int          # 0/1
    label_rank: int            # 0-4 quintile within day
    actual_return: float
    query_id: int              # Sequential date ID for LTR grouping


class DatasetBuilder:
    """Build training dataset from feature vectors and labels"""

    def __init__(self, profit_threshold: float = 0.02,
                 max_hold_days: int = None,
                 use_simple_label: bool = False):
        self.profit_threshold = profit_threshold
        self.max_hold_days = max_hold_days
        self.feature_engine = FeatureEngine()
        self.label_builder = LabelBuilder(profit_threshold=profit_threshold,
                                           max_hold_days=max_hold_days,
                                           use_simple_label=use_simple_label)

    def build(self, stock_data: List[Dict],
              all_day_bars: Dict[str, List[Bar]] = None) -> List[TrainingSample]:
        """
        Build training dataset from multiple stocks.

        Args:
            stock_data: List of dicts with keys:
                - 'code': str
                - 'day_bars': List[Bar]
                - 'min5_bars': Optional[List[Bar]]
            all_day_bars: Optional full market day bars for market regime feature calc

        Returns:
            List of TrainingSample
        """
        from features.feature_engine import calc_market_features

        all_samples = []

        # Step 2: Pre-calculate market features for all dates
        market_features_by_date = {}
        if all_day_bars:
            all_dates = set()
            for item in stock_data:
                for b in item['day_bars']:
                    d = b.dt.date() if hasattr(b.dt, 'date') else b.dt
                    all_dates.add(d)
            for d in all_dates:
                market_features_by_date[d] = calc_market_features(all_day_bars, d)

        for item in stock_data:
            code = item['code']
            day_bars = item['day_bars']
            min5_bars = item.get('min5_bars')

            # Generate feature vectors for all valid dates
            # Skip first 30 bars (min_history) and last 5 (need future for label)
            for i in range(30, len(day_bars) - 3):
                target_date = day_bars[i].dt.date() if hasattr(day_bars[i].dt, 'date') else day_bars[i].dt

                # Extract features with market regime
                market_stats = market_features_by_date.get(target_date)
                fv = self.feature_engine.extract(code, day_bars, min5_bars, target_date, market_stats)
                if fv is None:
                    continue

                # Compute label (need T+1 and T+2 data)
                lr = self.label_builder.compute_label(code, day_bars, min5_bars or [], target_date)
                if lr is None:
                    continue

                # Convert feature vector to numpy array (ordered)
                feature_dict = fv.to_dict()
                feature_names = self._get_feature_names()
                feature_vec = np.array([feature_dict.get(k, 0.0) for k in feature_names], dtype=np.float32)

                all_samples.append({
                    'date': target_date,
                    'code': code,
                    'features': feature_vec,
                    'actual_return': lr.actual_return,
                    'label_binary': lr.label,
                })

        # Assign rank labels and query IDs
        samples = self._assign_rank_labels(all_samples)
        return samples

    def _assign_rank_labels(self, raw_samples: List[Dict]) -> List[TrainingSample]:
        """Assign quintile rank labels within each date"""
        from collections import defaultdict

        # Group by date
        by_date: Dict[date, List[Dict]] = defaultdict(list)
        for s in raw_samples:
            by_date[s['date']].append(s)

        # Sort dates and assign query IDs
        sorted_dates = sorted(by_date.keys())
        date_to_qid = {d: i for i, d in enumerate(sorted_dates)}

        result = []
        for d, items in by_date.items():
            # Sort by actual return within date
            items_sorted = sorted(items, key=lambda x: x['actual_return'])
            n = len(items_sorted)

            for i, item in enumerate(items_sorted):
                # Quintile label: 0-4
                rank_label = min(4, int(i / max(1, n / 5)))

                result.append(TrainingSample(
                    code=item['code'],
                    date=d,
                    features=item['features'],
                    label_binary=item['label_binary'],
                    label_rank=rank_label,
                    actual_return=item['actual_return'],
                    query_id=date_to_qid[d]
                ))

        # Sort by query_id for LGB
        result.sort(key=lambda x: x.query_id)
        return result

    @staticmethod
    def _get_feature_names() -> List[str]:
        """Ordered feature names (must match FeatureVector.to_dict)"""
        return [
            'return_1d', 'return_5d', 'return_accel', 'return_zscore_20d',
            'upper_shadow_pct', 'lower_shadow_pct', 'body_pct', 'range_pct',
            'vol_ratio', 'amount_ratio', 'vol_price_divergence', 'price_position_boll',
            'trend_30m_bull', 'trend_60m_bull', 'alignment_score',
            'morning_thrust', 'afternoon_thrust', 'last_30min_trend',
            'close_to_high', 'intraday_range', 'pressure_ratio',
            'vwap_position', 'vwap_bounce_count', 'morning_vol', 'afternoon_vol',
            'limit_up_minute', 'limit_style', 'open_count', 'reseal_time',
            # Step 2: Market regime features
            'market_trend_20d', 'market_volatility_20d', 'limit_up_ratio', 'ma_bull_ratio',
        ]


class LightGBMRanker:
    """LightGBM Learning-to-Rank model wrapper"""

    DEFAULT_PARAMS = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [1, 3, 5],
        'learning_rate': 0.03,          # 降低学习率，提升稳定性
        'num_leaves': 31,               # 控制模型复杂度，防止过拟合
        'max_depth': 6,                 # 限制树深度（新增正则化）
        'min_data_in_leaf': 20,         # 增加叶子最小样本数
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'reg_alpha': 0.1,               # L1正则（新增）
        'reg_lambda': 0.1,              # L2正则（新增）
        'verbose': -1,
    }

    def __init__(self, params: Optional[Dict] = None):
        self.params = params or dict(self.DEFAULT_PARAMS)
        self.model = None
        self.feature_names = DatasetBuilder._get_feature_names()

    def fit(self, samples: List[TrainingSample],
            val_samples: Optional[List[TrainingSample]] = None,
            num_boost_round: int = 100,
            feature_selector=None) -> Dict:
        """
        Train LightGBM Ranker.

        Args:
            samples: Training samples
            val_samples: Optional validation samples
            num_boost_round: Number of boosting rounds
            feature_selector: Optional FeatureSelector for dimensionality reduction

        Returns:
            Training history dict
        """
        import lightgbm as lgb

        # 特征降维（如提供selector）
        if feature_selector is not None:
            samples, self.feature_names = feature_selector.transform(samples, self.feature_names)
            if val_samples:
                val_samples, _ = feature_selector.transform(val_samples, self.feature_names)
            print("  Feature selection: %d -> %d features" % (
                len(DatasetBuilder._get_feature_names()), len(self.feature_names)))

        X_train, y_train, group_train = self._to_lgb_format(samples)

        train_set = lgb.Dataset(X_train, label=y_train, group=group_train,
                                feature_name=self.feature_names)

        valid_sets = [train_set]
        valid_names = ['train']

        if val_samples:
            X_val, y_val, group_val = self._to_lgb_format(val_samples)
            val_set = lgb.Dataset(X_val, label=y_val, group=group_val,
                                  feature_name=self.feature_names)
            valid_sets.append(val_set)
            valid_names.append('valid')

        callbacks = []
        if val_samples:
            callbacks.append(lgb.early_stopping(stopping_rounds=20, verbose=False))

        self.model = lgb.train(
            self.params,
            train_set,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        return {
            'best_iteration': self.model.best_iteration,
            'feature_importance': dict(zip(self.feature_names,
                                           self.model.feature_importance().tolist())),
        }

    def predict(self, features: np.ndarray) -> float:
        """Predict rank score for single sample"""
        if self.model is None:
            raise RuntimeError("Model not trained")
        X = features.reshape(1, -1)
        return float(self.model.predict(X)[0])

    def predict_batch(self, samples: List[TrainingSample]) -> np.ndarray:
        """Predict rank scores for batch"""
        if self.model is None:
            raise RuntimeError("Model not trained")
        X = np.stack([s.features for s in samples])
        return self.model.predict(X)

    def save(self, path: str, train_start: Optional[date] = None,
             train_end: Optional[date] = None):
        """Save model to file with training metadata"""
        if self.model is None:
            raise RuntimeError("Model not trained")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'params': self.params,
                'feature_names': self.feature_names,
                'train_start': train_start,
                'train_end': train_end,
            }, f)

    def load(self, path: str):
        """Load model from file"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.params = data['params']
        self.feature_names = data['feature_names']
        self.train_start = data.get('train_start')
        self.train_end = data.get('train_end')
        # Auto-audit on load
        if self.train_end is not None and hasattr(self.train_end, 'year'):
            if self.train_end.year >= 2026:
                import warnings
                warnings.warn(
                    f"[MODEL AUDIT] Loaded model '{path}' was trained with data up to {self.train_end}. "
                    f"This model may contain leakage for 2026 backtests. Use with caution.",
                    RuntimeWarning
                )

    def audit_leakage(self, test_start: date) -> bool:
        """Check if model training data overlaps with test period"""
        if self.train_end is None:
            print("[AUDIT] WARNING: Model has no train_end metadata. Cannot verify leakage.")
            return False
        if self.train_end >= test_start:
            print(f"[AUDIT] FAILED: train_end ({self.train_end}) >= test_start ({test_start})")
            return True
        print(f"[AUDIT] PASSED: train_end ({self.train_end}) < test_start ({test_start})")
        return False

    @staticmethod
    def _to_lgb_format(samples: List[TrainingSample]) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """Convert samples to LightGBM format"""
        # Sort by query_id
        samples = sorted(samples, key=lambda s: s.query_id)

        X = np.stack([s.features for s in samples])
        y = np.array([s.label_rank for s in samples])

        # Group sizes
        groups = []
        current_qid = None
        current_count = 0
        for s in samples:
            if s.query_id != current_qid:
                if current_qid is not None:
                    groups.append(current_count)
                current_qid = s.query_id
                current_count = 0
            current_count += 1
        if current_count > 0:
            groups.append(current_count)

        return X, y, groups


class TimeSeriesCV:
    """Time-series cross-validation with purge gap"""

    def __init__(self, n_splits: int = 5, purge_gap: int = 5):
        """
        Args:
            n_splits: Number of CV folds
            purge_gap: Gap between train and val (in days)
        """
        self.n_splits = n_splits
        self.purge_gap = purge_gap

    def split(self, samples: List[TrainingSample]):
        """
        Generate train/val indices for time-series CV.

        Yields:
            (train_samples, val_samples)
        """
        # Get unique dates
        dates = sorted(set(s.date for s in samples))
        n_dates = len(dates)

        fold_size = n_dates // (self.n_splits + 1)

        for i in range(self.n_splits):
            train_end = fold_size * (i + 1)
            val_start = train_end + self.purge_gap
            val_end = min(val_start + fold_size, n_dates)

            if val_start >= n_dates:
                break

            train_dates = set(dates[:train_end])
            val_dates = set(dates[val_start:val_end])

            train_samples = [s for s in samples if s.date in train_dates]
            val_samples = [s for s in samples if s.date in val_dates]

            yield train_samples, val_samples


def evaluate_ranker(ranker: LightGBMRanker,
                    samples: List[TrainingSample]) -> Dict:
    """
    Evaluate ranker performance.

    Returns:
        Dict with metrics:
        - ndcg@1, ndcg@3, ndcg@5
        - top1_accuracy: % of days where top-1 pick is actually best
        - top3_positive_rate: % of positive samples in top-3 picks
    """
    from collections import defaultdict

    # Predict scores
    scores = ranker.predict_batch(samples)

    # Group by date
    by_date: Dict[date, List[Tuple]] = defaultdict(list)
    for s, score in zip(samples, scores):
        by_date[s.date].append((s, score))

    top1_correct = 0
    top3_pos_count = 0
    top3_total = 0

    for d, items in by_date.items():
        # Sort by predicted score (descending)
        sorted_by_pred = sorted(items, key=lambda x: x[1], reverse=True)
        # Sort by actual return (descending) for ground truth
        sorted_by_truth = sorted(items, key=lambda x: x[0].actual_return, reverse=True)

        # Top-1 accuracy
        if sorted_by_pred[0][0].code == sorted_by_truth[0][0].code:
            top1_correct += 1

        # Top-3 positive rate
        for i in range(min(3, len(sorted_by_pred))):
            top3_total += 1
            if sorted_by_pred[i][0].label_binary == 1:
                top3_pos_count += 1

    n_days = len(by_date)

    return {
        'top1_accuracy': top1_correct / n_days if n_days > 0 else 0,
        'top3_positive_rate': top3_pos_count / top3_total if top3_total > 0 else 0,
        'num_days': n_days,
        'num_samples': len(samples),
    }
