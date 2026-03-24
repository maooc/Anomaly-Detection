import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from scipy import stats
from typing import Dict, List, Tuple, Optional, Union
import warnings


class UnsupervisedEvaluator:
    def __init__(
        self,
        X: np.ndarray,
        labels: Optional[np.ndarray] = None,
        scores: Optional[np.ndarray] = None,
        model_names: Optional[List[str]] = None,
    ):
        self.X = X
        self.labels = labels
        self.scores = scores
        self.model_names = model_names or ["model"]
        self._validate_inputs()

    def _validate_inputs(self):
        if self.X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if self.labels is not None and len(self.labels) != len(self.X):
            raise ValueError("labels length must match X length")
        if self.scores is not None and len(self.scores) != len(self.X):
            raise ValueError("scores length must match X length")

    def compute_clustering_metrics(self) -> Dict[str, float]:
        if self.labels is None:
            raise ValueError("labels must be provided for clustering metrics")

        unique_labels = np.unique(self.labels)
        if len(unique_labels) < 2:
            warnings.warn(
                "Only one cluster found, some metrics may be meaningless",
                UserWarning
            )
            return {}

        metrics = {}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                metrics["silhouette_score"] = silhouette_score(
                    self.X, self.labels, sample_size=min(10000, len(self.X))
                )
            except Exception:
                metrics["silhouette_score"] = np.nan

            try:
                metrics["calinski_harabasz_score"] = calinski_harabasz_score(
                    self.X, self.labels
                )
            except Exception:
                metrics["calinski_harabasz_score"] = np.nan

            try:
                metrics["davies_bouldin_score"] = davies_bouldin_score(
                    self.X, self.labels
                )
            except Exception:
                metrics["davies_bouldin_score"] = np.nan

        return metrics

    def compute_score_distribution_metrics(self) -> Dict[str, float]:
        if self.scores is None:
            raise ValueError("scores must be provided for distribution metrics")

        metrics = {}
        metrics["score_mean"] = np.mean(self.scores)
        metrics["score_std"] = np.std(self.scores)
        metrics["score_median"] = np.median(self.scores)
        metrics["score_iqr"] = np.percentile(self.scores, 75) - np.percentile(
            self.scores, 25
        )
        metrics["score_skewness"] = stats.skew(self.scores)
        metrics["score_kurtosis"] = stats.kurtosis(self.scores)

        return metrics

    def compute_consistency_metrics(
        self, X_ref: np.ndarray, scores_ref: np.ndarray
    ) -> Dict[str, float]:
        metrics = {}

        ks_stat, ks_pvalue = stats.ks_2samp(self.scores, scores_ref)
        metrics["ks_statistic"] = ks_stat
        metrics["ks_pvalue"] = ks_pvalue

        try:
            ad_stat, ad_crit, ad_pvalue = stats.anderson_ksamp([self.scores, scores_ref])
            metrics["anderson_statistic"] = ad_stat
            metrics["anderson_pvalue"] = ad_pvalue[-1] if isinstance(ad_pvalue, (list, np.ndarray)) else ad_pvalue
        except Exception:
            metrics["anderson_statistic"] = np.nan
            metrics["anderson_pvalue"] = np.nan

        return metrics

    def compute_feature_stability(
        self, X_test: np.ndarray, feature_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        if X_test.shape[1] != self.X.shape[1]:
            raise ValueError("X_test must have the same number of features as X")

        metrics = {}

        for i in range(self.X.shape[1]):
            feat_train = self.X[:, i]
            feat_test = X_test[:, i]

            ks_stat, _ = stats.ks_2samp(feat_train, feat_test)
            mean_diff = np.abs(np.mean(feat_train) - np.mean(feat_test))
            std_ratio = np.std(feat_train) / np.max([np.std(feat_test), 1e-9])

            if feature_names is not None and i < len(feature_names):
                name = feature_names[i]
            else:
                name = f"feature_{i}"

            metrics[f"{name}_ks_stat"] = float(ks_stat)
            metrics[f"{name}_mean_diff"] = float(mean_diff)
            metrics[f"{name}_std_ratio"] = float(std_ratio)

        return metrics

    def get_full_report(
        self,
        X_ref: Optional[np.ndarray] = None,
        scores_ref: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Union[float, Dict[str, float]]]:
        report = {}

        if self.labels is not None:
            report["clustering_metrics"] = self.compute_clustering_metrics()

        if self.scores is not None:
            report["score_distribution"] = self.compute_score_distribution_metrics()

        if X_ref is not None and scores_ref is not None:
            report["consistency_metrics"] = self.compute_consistency_metrics(
                X_ref, scores_ref
            )

        if X_ref is not None:
            report["feature_stability"] = self.compute_feature_stability(
                X_ref, feature_names
            )

        return report


class ModelSelector:
    def __init__(self, metrics: Dict[str, Dict[str, float]]):
        self.metrics = metrics

    def select_best_model(
        self,
        weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[str, Dict[str, float]]:
        if weights is None:
            weights = {
                "silhouette_score": 0.3,
                "calinski_harabasz_score": 0.3,
                "davies_bouldin_score": -0.2,
                "ks_statistic": -0.2,
            }

        scores = {}
        for model_name, model_metrics in self.metrics.items():
            score = 0.0
            for metric_name, weight in weights.items():
                if metric_name in model_metrics:
                    score += model_metrics[metric_name] * weight
            scores[model_name] = float(score)

        best_model = max(scores.items(), key=lambda x: x[1])
        return best_model[0], scores

    def rank_models(
        self,
        weights: Optional[Dict[str, float]] = None,
    ) -> List[Tuple[str, float]]:
        if weights is None:
            weights = {
                "silhouette_score": 0.3,
                "calinski_harabasz_score": 0.3,
                "davies_bouldin_score": -0.2,
                "ks_statistic": -0.2,
            }

        scores = {}
        for model_name, model_metrics in self.metrics.items():
            score = 0.0
            for metric_name, weight in weights.items():
                if metric_name in model_metrics:
                    score += model_metrics[metric_name] * weight
            scores[model_name] = float(score)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked