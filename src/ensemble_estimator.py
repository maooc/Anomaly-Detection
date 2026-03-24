import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OutlierMixin, clone
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler
from sklearn.covariance import EllipticEnvelope
from typing import Dict, Tuple, List, Optional, Union
import warnings


class AnomalyEnsembleEstimator(BaseEstimator, OutlierMixin):
    def __init__(
        self,
        n_neighbors: int = 35,
        n_estimators: int = 300,
        contamination: float = 0.02,
        random_state: int = 42,
        novelty: bool = True,
        support_fraction: float = 0.7,
        voting_threshold: int = 2,
    ):
        self.n_neighbors = n_neighbors
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.novelty = novelty
        self.support_fraction = support_fraction
        self.voting_threshold = voting_threshold
        self._initialize_models()

    def _initialize_models(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.models_ = {
                "isolation_forest": IsolationForest(
                    n_estimators=self.n_estimators,
                    contamination=self.contamination,
                    random_state=self.random_state,
                    n_jobs=-1,
                ),
                "local_outlier_factor": LocalOutlierFactor(
                    n_neighbors=self.n_neighbors,
                    contamination=self.contamination,
                    novelty=self.novelty,
                    n_jobs=-1,
                ),
                "elliptic_envelope": EllipticEnvelope(
                    contamination=self.contamination,
                    random_state=self.random_state,
                    support_fraction=self.support_fraction,
                ),
            }

        self.scalers_ = {
            "isolation_forest": MinMaxScaler(feature_range=(0, 1)),
            "local_outlier_factor": MinMaxScaler(feature_range=(0, 1)),
            "elliptic_envelope": MinMaxScaler(feature_range=(0, 1)),
        }

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            X = X.values

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, model in self.models_.items():
                model.fit(X)
                scores = self._get_raw_scores(model, X, name, fit_phase=True)
                self.scalers_[name].fit(scores.reshape(-1, 1))

        return self

    def _get_raw_scores(
        self, model, X: np.ndarray, model_name: str, fit_phase: bool = False
    ) -> np.ndarray:
        if model_name == "isolation_forest":
            return -model.decision_function(X)
        elif model_name == "local_outlier_factor":
            if hasattr(model, "novelty") and model.novelty:
                return -model.decision_function(X)
            else:
                if fit_phase and hasattr(model, "negative_outlier_factor_"):
                    return -model.negative_outlier_factor_
                else:
                    return -model.decision_function(X)
        elif model_name == "elliptic_envelope":
            return -model.decision_function(X)
        else:
            raise ValueError(f"Unknown model: {model_name}")

    def predict(self, X) -> np.ndarray:
        """返回二分类预测结果 (1=正常, -1=异常) - 符合sklearn标准接口"""
        if isinstance(X, pd.DataFrame):
            X = X.values

        votes = np.zeros(len(X), dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, model in self.models_.items():
                pred = model.predict(X)
                votes += (pred == -1).astype(int)

        # 基于投票阈值返回结果
        return np.where(votes >= self.voting_threshold, -1, 1)

    def decision_function(self, X) -> np.ndarray:
        """返回异常分数 - 符合sklearn标准接口，越高表示越异常"""
        if isinstance(X, pd.DataFrame):
            X = X.values

        all_scores = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, model in self.models_.items():
                raw_score = self._get_raw_scores(model, X, name, fit_phase=False)
                normalized_score = self.scalers_[name].transform(
                    raw_score.reshape(-1, 1)
                ).flatten()
                all_scores.append(normalized_score)

        # 返回平均异常分数
        return np.mean(all_scores, axis=0)

    def predict_details(self, X) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """返回详细的各模型预测结果"""
        if isinstance(X, pd.DataFrame):
            X = X.values

        labels = {}
        scores = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, model in self.models_.items():
                raw_score = self._get_raw_scores(model, X, name, fit_phase=False)
                normalized_score = self.scalers_[name].transform(
                    raw_score.reshape(-1, 1)
                ).flatten()
                scores[name] = normalized_score
                labels[name] = (model.predict(X) == -1).astype(int)

        return labels, scores


class VotingMechanism:
    @staticmethod
    def hard_voting(labels: Dict[str, np.ndarray], threshold: int = 2) -> np.ndarray:
        votes = np.zeros_like(next(iter(labels.values())))
        for label in labels.values():
            votes += label
        return (votes >= threshold).astype(int)

    @staticmethod
    def compute_severity(scores: Dict[str, np.ndarray]) -> np.ndarray:
        score_matrix = np.array([score for score in scores.values()])
        return np.mean(score_matrix, axis=0)


class ThresholdAnalyzer:
    def __init__(self, scores: np.ndarray):
        self.scores = scores

    def get_threshold(self, method: str = "percentile", **kwargs) -> float:
        if method == "percentile":
            percentile = kwargs.get("percentile", 95)
            return np.percentile(self.scores, percentile)
        elif method == "zscore":
            z_thresh = kwargs.get("z_thresh", 3)
            return np.mean(self.scores) + z_thresh * np.std(self.scores)
        elif method == "iqr":
            q1, q3 = np.percentile(self.scores, [25, 75])
            iqr = q3 - q1
            return q3 + kwargs.get("iqr_factor", 1.5) * iqr
        else:
            raise ValueError(f"Unknown threshold method: {method}")