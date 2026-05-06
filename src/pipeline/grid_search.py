"""
LightGBM Hyperparameter Grid Search with Time-Series CV
"""

import sys
sys.path.insert(0, r"D:\ShortMLProject\src")

import pickle
import gzip
from pathlib import Path
from typing import Dict, List, Tuple
import json

from models.ranker import LightGBMRanker, TimeSeriesCV, evaluate_ranker


class GridSearch:
    """Grid search for LightGBM ranker hyperparameters"""

    def __init__(self, param_grid: Dict[str, List]):
        """
        Args:
            param_grid: {param_name: [values]}
        """
        self.param_grid = param_grid
        self.results = []

    def search(self, samples, n_splits: int = 3, purge_gap: int = 5) -> Dict:
        """
        Run grid search with time-series cross-validation.

        Returns:
            Best parameters and all results
        """
        import itertools

        keys = list(self.param_grid.keys())
        values = [self.param_grid[k] for k in keys]

        print("=" * 60)
        print("LightGBM Grid Search")
        print("=" * 60)
        print("Param grid: %s" % self.param_grid)
        print("Total combinations: %d" % (len(list(itertools.product(*values)))))
        print()

        best_score = -1
        best_params = None
        cv = TimeSeriesCV(n_splits=n_splits, purge_gap=purge_gap)

        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            print("Testing: %s" % params)

            scores = []
            for fold, (train, val) in enumerate(cv.split(samples)):
                ranker = LightGBMRanker(params={
                    **LightGBMRanker.DEFAULT_PARAMS,
                    **params,
                    'verbose': -1,
                })
                ranker.fit(train, val, num_boost_round=100)
                metrics = evaluate_ranker(ranker, val)
                scores.append(metrics['top3_positive_rate'])
                print("  Fold %d: top3_pos=%.1f%%" % (fold + 1, metrics['top3_positive_rate'] * 100))

            avg_score = sum(scores) / len(scores)
            print("  Avg top3_pos: %.1f%%" % (avg_score * 100))

            result = {
                'params': params,
                'avg_score': avg_score,
                'fold_scores': scores,
            }
            self.results.append(result)

            if avg_score > best_score:
                best_score = avg_score
                best_params = params
                print("  *** NEW BEST ***")

            print()

        print("=" * 60)
        print("Best params: %s" % best_params)
        print("Best avg top3_pos: %.1f%%" % (best_score * 100))
        print("=" * 60)

        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': self.results,
        }


def run_grid_search(samples_path: str = r"D:\ShortMLProject\data\training\training_samples.pkl.gz"):
    """Run grid search on pre-built training data"""
    print("Loading training data from %s..." % samples_path)
    with gzip.open(samples_path, 'rb') as f:
        samples = pickle.load(f)
    print("Loaded %d samples" % len(samples))

    # Downsample for speed if too many
    if len(samples) > 50000:
        import random
        samples = random.sample(samples, 50000)
        print("Downsampled to %d for grid search speed" % len(samples))

    param_grid = {
        'learning_rate': [0.03, 0.05, 0.1],
        'num_leaves': [15, 31, 63],
        'min_data_in_leaf': [5, 10, 20],
    }

    gs = GridSearch(param_grid)
    result = gs.search(samples, n_splits=3)

    # Save results
    output = Path(r"D:\ShortMLProject\data\training\grid_search_results.json")
    with open(output, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    print("Results saved to %s" % output)

    return result


if __name__ == "__main__":
    run_grid_search()
