import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.covariance import EllipticEnvelope
from scipy import stats
from typing import Dict, Tuple, List, Optional, Union
import warnings


class AnomalyModelConfig:
    def __init__(
        self,
        n_neighbors: int = 35,
        n_estimators: int = 300,
        contamination: float = 0.02,
        random_state: int = 42,
        novelty_detection: bool = True,
        support_fraction: float = 0.7,
    ):
        self.n_neighbors = n_neighbors
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.novelty_detection = novelty_detection
        self.support_fraction = support_fraction
        
    def to_dict(self):
        return {
            "n_neighbors": self.n_neighbors,
            "n_estimators": self.n_estimators,
            "contamination": self.contamination,
            "random_state": self.random_state,
            "novelty_detection": self.novelty_detection,
            "support_fraction": self.support_fraction,
        }


class AnomalyEnsemble:
    def __init__(self, config: Optional[AnomalyModelConfig] = None):
        self.config = config or AnomalyModelConfig()
        self.models = {}
        self.scalers = {}
        self._is_fitted = False
        self._initialize_models()

    def _initialize_models(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.models = {
                "isolation_forest": IsolationForest(
                    n_estimators=self.config.n_estimators,
                    contamination=self.config.contamination,
                    random_state=self.config.random_state,
                    n_jobs=-1,
                ),
                "local_outlier_factor": LocalOutlierFactor(
                    n_neighbors=self.config.n_neighbors,
                    contamination=self.config.contamination,
                    novelty=self.config.novelty_detection,
                    n_jobs=-1,
                ),
                "elliptic_envelope": EllipticEnvelope(
                    contamination=self.config.contamination,
                    random_state=self.config.random_state,
                    support_fraction=self.config.support_fraction,
                ),
            }

        self.scalers = {
            "isolation_forest": MinMaxScaler(feature_range=(0, 1)),
            "local_outlier_factor": MinMaxScaler(feature_range=(0, 1)),
            "elliptic_envelope": MinMaxScaler(feature_range=(0, 1)),
        }

    def fit(self, X: np.ndarray) -> "AnomalyEnsemble":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, model in self.models.items():
                model.fit(X)
                scores = self._get_raw_scores(model, X, name, fit_phase=True)
                self.scalers[name].fit(scores.reshape(-1, 1))

        self._is_fitted = True
        return self

    def _get_raw_scores(
        self, model: Union[IsolationForest, LocalOutlierFactor, EllipticEnvelope],
        X: np.ndarray,
        model_name: str,
        fit_phase: bool = False,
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

    def predict(
        self, X: np.ndarray, return_raw: bool = False
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        if not self._is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        labels = {}
        scores = {}
        raw_scores = {}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, model in self.models.items():
                raw_score = self._get_raw_scores(model, X, name, fit_phase=False)
                raw_scores[name] = raw_score
                normalized_score = self.scalers[name].transform(
                    raw_score.reshape(-1, 1)
                ).flatten()
                scores[name] = normalized_score
                labels[name] = (model.predict(X) == -1).astype(int)

        if return_raw:
            return labels, scores, raw_scores
        return labels, scores

    def decision_function(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        return self.predict(X)[1]


class HyperparameterSearch:
    def __init__(
        self,
        X: np.ndarray,
        random_state: int = 42,
    ):
        self.X = X
        self.random_state = random_state
        self.results = []
        
    def _evaluate_config(self, config: AnomalyModelConfig) -> Dict:
        ensemble = AnomalyEnsemble(config)
        ensemble.fit(self.X)
        labels, scores = ensemble.predict(self.X)
        
        metrics = {}
        for model_name, label in labels.items():
            if len(np.unique(label)) >= 2:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sil_score = silhouette_score(
                        self.X, label, sample_size=min(5000, len(self.X))
                    )
                    ch_score = calinski_harabasz_score(self.X, label)
                metrics[model_name] = {
                    "silhouette": sil_score,
                    "calinski_harabasz": ch_score,
                    "anomaly_ratio": np.mean(label),
                }
            else:
                metrics[model_name] = {
                    "silhouette": np.nan,
                    "calinski_harabasz": np.nan,
                    "anomaly_ratio": np.mean(label),
                }
        
        avg_sil = np.nanmean([m["silhouette"] for m in metrics.values()])
        avg_ch = np.nanmean([m["calinski_harabasz"] for m in metrics.values()])
        
        return {
            "config": config.to_dict(),
            "metrics": metrics,
            "avg_silhouette": avg_sil,
            "avg_calinski_harabasz": avg_ch,
            "composite_score": 0.5 * avg_sil + 0.5 * np.log1p(avg_ch) / 10,
        }
    
    def search(
        self,
        n_neighbors_options: List[int] = [15, 25, 35, 50],
        n_estimators_options: List[int] = [100, 200, 300],
        contamination_options: List[float] = [0.01, 0.02, 0.05],
    ) -> Tuple[AnomalyModelConfig, List[Dict]]:
        
        results = []
        
        for n_neighbors in n_neighbors_options:
            for n_estimators in n_estimators_options:
                for contamination in contamination_options:
                    config = AnomalyModelConfig(
                        n_neighbors=n_neighbors,
                        n_estimators=n_estimators,
                        contamination=contamination,
                        random_state=self.random_state,
                    )
                    result = self._evaluate_config(config)
                    results.append(result)
                    print(f"测试配置: n_neighbors={n_neighbors}, n_estimators={n_estimators}, "
                          f"contamination={contamination}, score={result['composite_score']:.4f}")
        
        results_sorted = sorted(results, key=lambda x: x["composite_score"], reverse=True)
        best_result = results_sorted[0]
        best_config = AnomalyModelConfig(**best_result["config"])
        
        print(f"\n最佳配置: {best_config.to_dict()}")
        print(f"最佳综合得分: {best_result['composite_score']:.4f}")
        
        return best_config, results_sorted


class ThresholdAnalyzer:
    def __init__(self, scores: np.ndarray):
        self.scores = scores
        self._compute_statistics()

    def _compute_statistics(self):
        self.mean = np.mean(self.scores)
        self.std = np.std(self.scores)
        self.median = np.median(self.scores)
        self.iqr = np.percentile(self.scores, 75) - np.percentile(self.scores, 25)
        self.kde = stats.gaussian_kde(self.scores)

    def get_threshold(self, method: str = "zscore", **kwargs) -> float:
        if method == "zscore":
            z_thresh = kwargs.get("z_thresh", 3.0)
            return self.mean + z_thresh * self.std
        elif method == "iqr":
            iqr_thresh = kwargs.get("iqr_thresh", 1.5)
            return np.percentile(self.scores, 75) + iqr_thresh * self.iqr
        elif method == "percentile":
            percentile = kwargs.get("percentile", 95)
            return np.percentile(self.scores, percentile)
        elif method == "kde":
            threshold = kwargs.get("prob_threshold", 0.01)
            sorted_scores = np.sort(self.scores)
            cdf = np.array([self.kde.integrate_box_1d(-np.inf, s) for s in sorted_scores])
            idx = np.argmax(cdf >= (1 - threshold))
            return sorted_scores[idx]
        else:
            raise ValueError(f"Unknown threshold method: {method}")

    def get_outlier_mask(self, threshold: float) -> np.ndarray:
        return self.scores >= threshold
    
    def get_statistics(self) -> Dict:
        return {
            "mean": float(self.mean),
            "std": float(self.std),
            "median": float(self.median),
            "iqr": float(self.iqr),
            "threshold_zscore_3": float(self.get_threshold("zscore", z_thresh=3)),
            "threshold_iqr_1.5": float(self.get_threshold("iqr", iqr_thresh=1.5)),
            "threshold_percentile_95": float(self.get_threshold("percentile", percentile=95)),
            "threshold_percentile_98": float(self.get_threshold("percentile", percentile=98)),
        }


class VotingMechanism:
    @staticmethod
    def hard_voting(labels: Dict[str, np.ndarray], threshold: int = 2) -> np.ndarray:
        label_matrix = np.column_stack(list(labels.values()))
        votes = np.sum(label_matrix, axis=1)
        return (votes >= threshold).astype(int)

    @staticmethod
    def weighted_voting(
        labels: Dict[str, np.ndarray],
        scores: Dict[str, np.ndarray],
        vote_threshold: int = 1,
        score_threshold: float = 0.5,
    ) -> np.ndarray:
        label_matrix = np.column_stack(list(labels.values()))
        score_matrix = np.column_stack(list(scores.values()))
        weighted_votes = np.sum(label_matrix * score_matrix, axis=1)
        return (weighted_votes >= score_threshold).astype(int)

    @staticmethod
    def compute_severity(
        scores: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        score_matrix = np.column_stack(list(scores.values()))
        if weights is None:
            return np.mean(score_matrix, axis=1)
        else:
            weight_vector = np.array([weights[name] for name in scores.keys()])
            return np.average(score_matrix, axis=1, weights=weight_vector)