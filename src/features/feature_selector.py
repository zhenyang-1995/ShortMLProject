"""
特征选择与降维模块

基于互信息（Mutual Information）筛选最具预测力的特征，
解决当前100+特征 vs ~1000正样本的过拟合风险。
"""

from typing import List, Dict, Tuple
import numpy as np


class FeatureSelector:
    """
    特征选择器：基于互信息或LightGBM重要性筛选Top-K特征
    """

    def __init__(self, k: int = 30):
        """
        Args:
            k: 保留的特征数量
        """
        self.k = k
        self.selected_feature_names: List[str] = []
        self.feature_scores: Dict[str, float] = {}

    def fit_mutual_info(self, samples: List, feature_names: List[str]) -> List[str]:
        """
        基于互信息筛选特征
        
        Args:
            samples: TrainingSample 列表
            feature_names: 特征名列表
            
        Returns:
            筛选后的特征名列表
        """
        try:
            from sklearn.feature_selection import mutual_info_classif
        except ImportError:
            print("[WARN] sklearn not available, falling back to LightGBM importance")
            return self.fit_lgb_importance(samples, feature_names)

        # 构建特征矩阵和标签
        X = np.array([s.features for s in samples])
        y = np.array([s.label_binary for s in samples])

        # 处理NaN/Inf
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # 计算互信息
        mi_scores = mutual_info_classif(X, y, random_state=42)

        # 排序并选择Top-K
        feature_mi = list(zip(feature_names, mi_scores))
        feature_mi.sort(key=lambda x: x[1], reverse=True)

        self.selected_feature_names = [name for name, _ in feature_mi[:self.k]]
        self.feature_scores = {name: score for name, score in feature_mi}

        print("Feature selection (Mutual Information):")
        print("  Total features: %d, Selected: %d" % (len(feature_names), len(self.selected_feature_names)))
        print("  Top 10:")
        for name, score in feature_mi[:10]:
            print("    %s: %.4f" % (name, score))

        return self.selected_feature_names

    def fit_lgb_importance(self, samples: List, feature_names: List[str]) -> List[str]:
        """
        基于LightGBM feature_importance筛选特征（sklearn不可用时回退）
        
        Args:
            samples: TrainingSample 列表
            feature_names: 特征名列表
            
        Returns:
            筛选后的特征名列表
        """
        import lightgbm as lgb

        X = np.array([s.features for s in samples])
        y = np.array([s.label_binary for s in samples])
        group = []
        current_date = None
        current_count = 0
        for s in samples:
            if s.date != current_date:
                if current_count > 0:
                    group.append(current_count)
                current_date = s.date
                current_count = 0
            current_count += 1
        if current_count > 0:
            group.append(current_count)

        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        train_set = lgb.Dataset(X, label=y, group=group)

        params = {
            'objective': 'lambdarank',
            'metric': 'ndcg',
            'learning_rate': 0.05,
            'num_leaves': 31,
            'verbose': -1,
        }

        model = lgb.train(params, train_set, num_boost_round=50)
        importance = model.feature_importance(importance_type='gain')

        feature_imp = list(zip(feature_names, importance))
        feature_imp.sort(key=lambda x: x[1], reverse=True)

        self.selected_feature_names = [name for name, _ in feature_imp[:self.k]]
        self.feature_scores = {name: score for name, score in feature_imp}

        print("Feature selection (LightGBM Importance):")
        print("  Total features: %d, Selected: %d" % (len(feature_names), len(self.selected_feature_names)))
        print("  Top 10:")
        for name, score in feature_imp[:10]:
            print("    %s: %.4f" % (name, score))

        return self.selected_feature_names

    def transform(self, samples: List, feature_names: List[str]) -> Tuple[List, List[str]]:
        """
        根据已选择的特征，对样本进行降维
        
        Returns:
            (transformed_samples, selected_feature_names)
        """
        if not self.selected_feature_names:
            raise ValueError("FeatureSelector not fitted. Call fit_* first.")

        # 获取选中特征的索引
        selected_indices = [feature_names.index(name) for name in self.selected_feature_names if name in feature_names]

        if not selected_indices:
            raise ValueError("No selected features found in feature_names")

        # 创建新样本（只保留选中特征）
        transformed = []
        for s in samples:
            new_features = s.features[selected_indices]
            # 创建新的样本对象（浅拷贝，替换features）
            from dataclasses import replace
            new_s = replace(s, features=new_features)
            transformed.append(new_s)

        return transformed, self.selected_feature_names
