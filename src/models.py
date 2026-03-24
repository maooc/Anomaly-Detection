import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy import stats
from typing import Dict, List, Tuple, Optional, Any
import warnings


class AnomalyDetectionConfig:
    """异常检测模型配置类"""

    def __init__(self,
                 contamination: float = 0.02,
                 random_state: int = 42,
                 iso_n_estimators: int = 300,
                 iso_max_samples: str = 'auto',
                 iso_max_features: float = 1.0,
                 lof_n_neighbors: int = 35,
                 lof_metric: str = 'minkowski',
                 lof_algorithm: str = 'auto',
                 zscore_threshold: float = 3.5):
        self.contamination = contamination
        self.random_state = random_state
        self.iso_n_estimators = iso_n_estimators
        self.iso_max_samples = iso_max_samples
        self.iso_max_features = iso_max_features
        self.lof_n_neighbors = lof_n_neighbors
        self.lof_metric = lof_metric
        self.lof_algorithm = lof_algorithm
        self.zscore_threshold = zscore_threshold


class RobustNormalizer:
    """基于统计分布的鲁棒归一化器"""

    def __init__(self, method: str = 'robust'):
        """
        Args:
            method: 归一化方法，可选 'minmax', 'robust', 'zscore', 'percentile'
        """
        self.method = method
        self.params_ = {}

    def fit(self, scores: np.ndarray):
        """拟合归一化参数"""
        scores = np.asarray(scores)

        if self.method == 'minmax':
            self.params_['min'] = np.min(scores)
            self.params_['max'] = np.max(scores)
        elif self.method == 'robust':
            self.params_['median'] = np.median(scores)
            self.params_['iqr'] = np.percentile(scores, 75) - np.percentile(scores, 25)
            self.params_['iqr'] = max(self.params_['iqr'], 1e-9)
        elif self.method == 'zscore':
            self.params_['mean'] = np.mean(scores)
            self.params_['std'] = np.std(scores)
            self.params_['std'] = max(self.params_['std'], 1e-9)
        elif self.method == 'percentile':
            self.params_['p5'] = np.percentile(scores, 5)
            self.params_['p95'] = np.percentile(scores, 95)
            self.params_['range'] = max(self.params_['p95'] - self.params_['p5'], 1e-9)

        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        """应用归一化"""
        scores = np.asarray(scores)

        if self.method == 'minmax':
            return (scores - self.params_['min']) / max(1e-9, self.params_['max'] - self.params_['min'])
        elif self.method == 'robust':
            return (scores - self.params_['median']) / self.params_['iqr']
        elif self.method == 'zscore':
            return (scores - self.params_['mean']) / self.params_['std']
        elif self.method == 'percentile':
            return (scores - self.params_['p5']) / self.params_['range']
        else:
            return scores

    def fit_transform(self, scores: np.ndarray) -> np.ndarray:
        return self.fit(scores).transform(scores)


class MultiModalScoreAggregator:
    """多模态异常分数聚合器"""

    def __init__(self, weights: Optional[Dict[str, float]] = None,
                 normalization_method: str = 'robust'):
        """
        Args:
            weights: 各模型权重，如 {'iso': 0.4, 'lof': 0.4, 'zscore': 0.2}
            normalization_method: 归一化方法
        """
        self.weights = weights or {'iso': 0.4, 'lof': 0.4, 'zscore': 0.2}
        self.normalization_method = normalization_method
        self.normalizers_ = {}

    def fit(self, scores_dict: Dict[str, np.ndarray]):
        """拟合各分数的归一化器"""
        for model_name, scores in scores_dict.items():
            normalizer = RobustNormalizer(method=self.normalization_method)
            self.normalizers_[model_name] = normalizer.fit(scores)
        return self

    def transform(self, scores_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """归一化各模型分数"""
        normalized = {}
        for model_name, scores in scores_dict.items():
            if model_name in self.normalizers_:
                normalized[model_name] = self.normalizers_[model_name].transform(scores)
            else:
                normalized[model_name] = scores
        return normalized

    def aggregate(self, scores_dict: Dict[str, np.ndarray]) -> np.ndarray:
        """聚合多模型分数"""
        normalized = self.transform(scores_dict)

        # 应用权重
        weighted_sum = np.zeros(len(list(scores_dict.values())[0]))
        total_weight = 0

        for model_name, scores in normalized.items():
            weight = self.weights.get(model_name, 0.33)
            # 将分数映射到 [0, 1] 范围
            scores_mapped = 1 / (1 + np.exp(-scores))  # sigmoid映射
            weighted_sum += weight * scores_mapped
            total_weight += weight

        if total_weight > 0:
            weighted_sum /= total_weight

        return weighted_sum


class AnomalyDetector:
    """异常检测器 - 支持训练和推理"""

    def __init__(self, config: Optional[AnomalyDetectionConfig] = None):
        self.config = config or AnomalyDetectionConfig()
        self.iso_model_ = None
        self.lof_model_ = None
        self.scaler_ = RobustScaler()
        self.is_fitted_ = False
        self.aggregator_ = MultiModalScoreAggregator()
        self.feature_cols_ = None

    def fit(self, X: pd.DataFrame, feature_cols: List[str]):
        """
        训练异常检测模型

        Args:
            X: 特征DataFrame
            feature_cols: 用于训练的特征列
        """
        self.feature_cols_ = feature_cols
        X_features = X[feature_cols].fillna(0)

        # 标准化特征
        X_scaled = self.scaler_.fit_transform(X_features)

        # 训练 Isolation Forest
        self.iso_model_ = IsolationForest(
            n_estimators=self.config.iso_n_estimators,
            contamination=self.config.contamination,
            random_state=self.config.random_state,
            max_samples=self.config.iso_max_samples,
            max_features=self.config.iso_max_features,
            n_jobs=-1
        )
        self.iso_model_.fit(X_scaled)

        # 训练 Local Outlier Factor (使用 novelty=True 以支持推理)
        self.lof_model_ = LocalOutlierFactor(
            n_neighbors=self.config.lof_n_neighbors,
            contamination=self.config.contamination,
            metric=self.config.lof_metric,
            algorithm=self.config.lof_algorithm,
            novelty=True,  # 关键：启用novelty模式以支持predict
            n_jobs=-1
        )
        self.lof_model_.fit(X_scaled)

        self.is_fitted_ = True

        # 计算训练集分数以拟合聚合器
        scores = self._compute_scores(X_scaled)
        self.aggregator_.fit({
            'iso': scores['iso_score'],
            'lof': scores['lof_score'],
            'zscore': scores['zscore_score']
        })

        return self

    def predict(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """
        对新样本进行异常检测预测

        Args:
            X: 特征DataFrame

        Returns:
            包含预测结果的字典
        """
        if not self.is_fitted_:
            raise ValueError("Model not fitted. Call fit() first.")

        X_features = X[self.feature_cols_].fillna(0)
        X_scaled = self.scaler_.transform(X_features)

        scores = self._compute_scores(X_scaled)

        # 聚合分数
        severity = self.aggregator_.aggregate({
            'iso': scores['iso_score'],
            'lof': scores['lof_score'],
            'zscore': scores['zscore_score']
        })

        return {
            'iso_label': scores['iso_label'],
            'lof_label': scores['lof_label'],
            'zscore_label': scores['zscore_label'],
            'iso_score': scores['iso_score'],
            'lof_score': scores['lof_score'],
            'zscore_score': scores['zscore_score'],
            'severity': severity,
            'votes': scores['votes']
        }

    def _compute_scores(self, X_scaled: np.ndarray) -> Dict[str, np.ndarray]:
        """计算各模型的异常分数"""
        # Isolation Forest
        iso_labels = self.iso_model_.predict(X_scaled)
        iso_score = -self.iso_model_.decision_function(X_scaled)

        # Local Outlier Factor (novelty mode)
        lof_labels = self.lof_model_.predict(X_scaled)
        lof_score = -self.lof_model_.decision_function(X_scaled)

        # Z-score based (使用特征的异常程度)
        zscore_score = np.mean(np.abs(X_scaled), axis=1)
        zscore_label = (zscore_score >= self.config.zscore_threshold).astype(int) * 2 - 1

        # 投票
        iso_binary = (iso_labels == -1).astype(int)
        lof_binary = (lof_labels == -1).astype(int)
        zscore_binary = (zscore_label == -1).astype(int)
        votes = iso_binary + lof_binary + zscore_binary

        return {
            'iso_label': iso_labels,
            'lof_label': lof_labels,
            'zscore_label': zscore_label,
            'iso_score': iso_score,
            'lof_score': lof_score,
            'zscore_score': zscore_score,
            'votes': votes
        }


class ModelEvaluator:
    """无监督异常检测模型评估器"""

    @staticmethod
    def compute_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
        """计算轮廓系数"""
        try:
            if len(np.unique(labels)) > 1:
                return silhouette_score(X, labels)
            return 0.0
        except Exception as e:
            warnings.warn(f"Could not compute silhouette score: {e}")
            return 0.0

    @staticmethod
    def compute_calinski_harabasz_score(X: np.ndarray, labels: np.ndarray) -> float:
        """计算Calinski-Harabasz指数"""
        try:
            if len(np.unique(labels)) > 1:
                return calinski_harabasz_score(X, labels)
            return 0.0
        except Exception as e:
            warnings.warn(f"Could not compute CH score: {e}")
            return 0.0

    @staticmethod
    def compute_davies_bouldin_score(X: np.ndarray, labels: np.ndarray) -> float:
        """计算Davies-Bouldin指数"""
        try:
            if len(np.unique(labels)) > 1:
                return davies_bouldin_score(X, labels)
            return 0.0
        except Exception as e:
            warnings.warn(f"Could not compute DB score: {e}")
            return 0.0

    @staticmethod
    def compute_distribution_consistency(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """计算异常分数分布一致性统计"""
        normal_scores = scores[labels == 1]
        anomaly_scores = scores[labels == -1]

        if len(anomaly_scores) == 0 or len(normal_scores) == 0:
            return {'ks_statistic': 0.0, 'p_value': 1.0, 'separation': 0.0}

        # KS检验
        ks_stat, p_value = stats.ks_2samp(normal_scores, anomaly_scores)

        # 分离度 (均值差异)
        separation = (np.mean(anomaly_scores) - np.mean(normal_scores)) / \
                     (np.std(scores) + 1e-9)

        return {
            'ks_statistic': ks_stat,
            'p_value': p_value,
            'separation': separation
        }

    @staticmethod
    def threshold_analysis(scores: np.ndarray, percentiles: List[int] = [90, 95, 99]) -> Dict[int, float]:
        """阈值分析 - 返回各百分位数对应的阈值"""
        return {p: np.percentile(scores, p) for p in percentiles}

    @classmethod
    def evaluate(cls, X: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
        """综合评估"""
        results = {
            'silhouette_score': cls.compute_silhouette_score(X, labels),
            'calinski_harabasz_score': cls.compute_calinski_harabasz_score(X, labels),
            'davies_bouldin_score': cls.compute_davies_bouldin_score(X, labels),
            'distribution_consistency': cls.compute_distribution_consistency(scores, labels),
            'threshold_analysis': cls.threshold_analysis(scores),
            'n_anomalies': int(np.sum(labels == -1)),
            'anomaly_ratio': float(np.mean(labels == -1))
        }
        return results
