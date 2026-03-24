import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import silhouette_score
from scipy import stats
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings


class DataFrameSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns: List[str]):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None) -> "DataFrameSelector":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        available_cols = [c for c in self.columns if c in X.columns]
        return X[available_cols].copy()


class DataCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, amount_min_threshold: float = -1000):
        self.amount_min_threshold = amount_min_threshold
        self._original_columns: List[str] = []
        self._n_removed_duplicates: int = 0
        self._n_removed_invalid: int = 0

    def fit(self, X: pd.DataFrame, y=None) -> "DataCleaner":
        self._original_columns = X.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        n_before = len(df)
        df = df.drop_duplicates(subset=["tx_id"])
        self._n_removed_duplicates = n_before - len(df)
        n_before = len(df)
        df = df[df["amount"] > self.amount_min_threshold].copy()
        self._n_removed_invalid = n_before - len(df)
        return df

    def get_removal_stats(self) -> Dict[str, int]:
        return {
            "removed_duplicates": self._n_removed_duplicates,
            "removed_invalid_amounts": self._n_removed_invalid,
        }


class RollingFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        rolling_windows: List[int] = [7],
        group_col: str = "customer_id",
        value_col: str = "amount",
        date_col: str = "date",
    ):
        self.rolling_windows = rolling_windows
        self.group_col = group_col
        self.value_col = value_col
        self.date_col = date_col
        self._feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> "RollingFeatureTransformer":
        self._feature_names = []
        for w in self.rolling_windows:
            self._feature_names.extend([
                f"roll_mean_{w}",
                f"roll_std_{w}",
                f"roll_min_{w}",
                f"roll_max_{w}",
                f"zscore_{w}",
            ])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = df.sort_values([self.group_col, self.date_col])

        for w in self.rolling_windows:
            roll_mean = df.groupby(self.group_col)[self.value_col].transform(
                lambda s: s.rolling(w, min_periods=1).mean()
            )
            roll_std = df.groupby(self.group_col)[self.value_col].transform(
                lambda s: s.rolling(w, min_periods=1).std()
            ).fillna(0.0)
            roll_min = df.groupby(self.group_col)[self.value_col].transform(
                lambda s: s.rolling(w, min_periods=1).min()
            )
            roll_max = df.groupby(self.group_col)[self.value_col].transform(
                lambda s: s.rolling(w, min_periods=1).max()
            )

            df[f"roll_mean_{w}"] = roll_mean
            df[f"roll_std_{w}"] = roll_std
            df[f"roll_min_{w}"] = roll_min
            df[f"roll_max_{w}"] = roll_max
            df[f"zscore_{w}"] = (df[self.value_col] - roll_mean) / roll_std.replace(0, 1e-9)

        return df

    def get_feature_names(self) -> List[str]:
        return self._feature_names


class TimeFeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, date_col: str = "date"):
        self.date_col = date_col
        self._feature_names: List[str] = [
            "dayofweek",
            "month",
            "dayofmonth",
            "is_weekend",
            "weekofyear",
        ]

    def fit(self, X: pd.DataFrame, y=None) -> "TimeFeatureTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df["dayofweek"] = df[self.date_col].dt.dayofweek
        df["month"] = df[self.date_col].dt.month
        df["dayofmonth"] = df[self.date_col].dt.day
        df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
        df["weekofyear"] = df[self.date_col].dt.isocalendar().week.astype(int)
        return df

    def get_feature_names(self) -> List[str]:
        return self._feature_names


class FeaturePreprocessor(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        numeric_features: List[str],
        categorical_features: List[str],
    ):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self._preprocessor: Optional[ColumnTransformer] = None
        self._feature_names: List[str] = []

    def fit(self, X: pd.DataFrame, y=None) -> "FeaturePreprocessor":
        available_numeric = [f for f in self.numeric_features if f in X.columns]
        available_categorical = [f for f in self.categorical_features if f in X.columns]

        numeric_transformer = Pipeline([
            ("scaler", StandardScaler()),
        ])

        categorical_transformer = Pipeline([
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        transformers = []
        if available_numeric:
            transformers.append(("num", numeric_transformer, available_numeric))
        if available_categorical:
            transformers.append(("cat", categorical_transformer, available_categorical))

        self._preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )
        self._preprocessor.fit(X)

        self._feature_names = self._get_feature_names_out(available_numeric, available_categorical)

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self._preprocessor.transform(X)

    def _get_feature_names_out(self, numeric_cols: List[str], categorical_cols: List[str]) -> List[str]:
        feature_names = list(numeric_cols)
        if categorical_cols:
            cat_transformer = self._preprocessor.named_transformers_["cat"]
            ohe = cat_transformer.named_steps["onehot"]
            cat_names = ohe.get_feature_names_out(categorical_cols)
            feature_names.extend(cat_names.tolist())
        return feature_names

    def get_feature_names(self) -> List[str]:
        return self._feature_names


class AnomalyDetectorEnsemble(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        contamination: float = 0.02,
        random_state: int = 42,
        iso_n_estimators: int = 300,
        lof_n_neighbors: int = 35,
    ):
        self.contamination = contamination
        self.random_state = random_state
        self.iso_n_estimators = iso_n_estimators
        self.lof_n_neighbors = lof_n_neighbors

        self.iso_model_: Optional[IsolationForest] = None
        self.lof_model_: Optional[LocalOutlierFactor] = None
        self._fitted: bool = False

    def fit(self, X: np.ndarray, y=None) -> "AnomalyDetectorEnsemble":
        self.iso_model_ = IsolationForest(
            n_estimators=self.iso_n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.iso_model_.fit(X)

        self.lof_model_ = LocalOutlierFactor(
            n_neighbors=self.lof_n_neighbors,
            contamination=self.contamination,
            novelty=True,
            n_jobs=-1,
        )
        self.lof_model_.fit(X)

        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Model must be fitted before transform")

        iso_scores = -self.iso_model_.decision_function(X)
        lof_scores = -self.lof_model_.score_samples(X)

        return np.column_stack([iso_scores, lof_scores])

    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        if not self._fitted:
            raise ValueError("Model must be fitted before prediction")

        iso_labels = self.iso_model_.predict(X)
        iso_scores = -self.iso_model_.decision_function(X)

        lof_labels = self.lof_model_.predict(X)
        lof_scores = -self.lof_model_.score_samples(X)

        return {
            "iso_label": (iso_labels == -1).astype(int),
            "iso_score": iso_scores,
            "lof_label": (lof_labels == -1).astype(int),
            "lof_score": lof_scores,
        }

    def fit_predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        self.fit(X)
        return self.predict(X)


class EndToEndAnomalyPipeline:
    def __init__(
        self,
        numeric_features: List[str] = None,
        categorical_features: List[str] = None,
        rolling_windows: List[int] = [7],
        contamination: float = 0.02,
        random_state: int = 42,
        iso_n_estimators: int = 300,
        lof_n_neighbors: int = 35,
        amount_min_threshold: float = -1000,
    ):
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.rolling_windows = rolling_windows
        self.contamination = contamination
        self.random_state = random_state
        self.iso_n_estimators = iso_n_estimators
        self.lof_n_neighbors = lof_n_neighbors
        self.amount_min_threshold = amount_min_threshold

        self._build_pipeline()
        self._fitted: bool = False
        self._training_stats: Dict[str, Any] = {}
        self._last_prepared_df: Optional[pd.DataFrame] = None

    def _build_pipeline(self):
        self.cleaner_ = DataCleaner(amount_min_threshold=self.amount_min_threshold)
        self.time_transformer_ = TimeFeatureTransformer()
        self.rolling_transformer_ = RollingFeatureTransformer(rolling_windows=self.rolling_windows)

        if self.numeric_features is None:
            self.numeric_features = [
                "amount", "zscore_7", "roll_mean_7", "roll_std_7",
                "dayofweek", "month", "dayofmonth", "is_weekend", "weekofyear"
            ]
        if self.categorical_features is None:
            self.categorical_features = ["category"]

        self.feature_preprocessor_ = FeaturePreprocessor(
            numeric_features=self.numeric_features,
            categorical_features=self.categorical_features,
        )

        self.detector_ = AnomalyDetectorEnsemble(
            contamination=self.contamination,
            random_state=self.random_state,
            iso_n_estimators=self.iso_n_estimators,
            lof_n_neighbors=self.lof_n_neighbors,
        )

        self.pipeline_ = Pipeline([
            ("cleaner", self.cleaner_),
            ("time_features", self.time_transformer_),
            ("rolling_features", self.rolling_transformer_),
            ("preprocessor", self.feature_preprocessor_),
            ("detector", self.detector_),
        ])

    def _prepare_dataframe(self, df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
        if is_training:
            df = self.cleaner_.fit_transform(df)
            df = self.time_transformer_.fit_transform(df)
            df = self.rolling_transformer_.fit_transform(df)
        else:
            df = self.cleaner_.transform(df)
            df = self.time_transformer_.transform(df)
            df = self.rolling_transformer_.transform(df)
        return df

    def fit(self, df: pd.DataFrame) -> "EndToEndAnomalyPipeline":
        df_prepared = self._prepare_dataframe(df, is_training=True)
        self._last_prepared_df = df_prepared

        X = self.feature_preprocessor_.fit_transform(df_prepared)

        self.detector_.fit(X)

        self._training_stats = {
            "n_samples": len(df_prepared),
            "n_features": X.shape[1],
            "feature_names": self.feature_preprocessor_.get_feature_names(),
            "cleaner_stats": self.cleaner_.get_removal_stats(),
        }

        self._fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        if not self._fitted:
            raise ValueError("Pipeline must be fitted before prediction")

        df_prepared = self._prepare_dataframe(df, is_training=False)
        X = self.feature_preprocessor_.transform(df_prepared)

        predictions = self.detector_.predict(X)

        return {
            "predictions": predictions,
            "prepared_df": df_prepared,
            "X_transformed": X,
        }

    def fit_predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        self.fit(df)

        df_prepared = self._last_prepared_df
        X = self.feature_preprocessor_.transform(df_prepared)

        predictions = self.detector_.predict(X)

        return {
            "predictions": predictions,
            "prepared_df": df_prepared,
            "X_transformed": X,
        }

    def score_samples(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Pipeline must be fitted before scoring")

        df_prepared = self._prepare_dataframe(df, is_training=False)
        X = self.feature_preprocessor_.transform(df_prepared)

        return self.detector_.transform(X)

    def get_training_stats(self) -> Dict[str, Any]:
        return self._training_stats


class ScoreAggregator:
    @staticmethod
    def robust_normalize(scores: np.ndarray, method: str = "robust") -> np.ndarray:
        scores = np.asarray(scores).flatten()

        if method == "minmax":
            s_min, s_max = scores.min(), scores.max()
            if s_max - s_min < 1e-9:
                return np.zeros_like(scores)
            return (scores - s_min) / (s_max - s_min)

        elif method == "robust":
            median = np.median(scores)
            iqr = np.percentile(scores, 75) - np.percentile(scores, 25)
            if iqr < 1e-9:
                iqr = np.std(scores) if np.std(scores) > 1e-9 else 1.0
            normalized = (scores - median) / iqr
            return np.clip(
                (normalized - normalized.min()) / (normalized.max() - normalized.min() + 1e-9),
                0, 1
            )

        elif method == "zscore":
            mean, std = scores.mean(), scores.std()
            if std < 1e-9:
                return np.zeros_like(scores)
            normalized = (scores - mean) / std
            return np.clip(
                (normalized - normalized.min()) / (normalized.max() - normalized.min() + 1e-9),
                0, 1
            )

        elif method == "rank":
            ranks = stats.rankdata(scores)
            return (ranks - 1) / (len(ranks) - 1 + 1e-9)

        else:
            raise ValueError(f"Unknown normalization method: {method}")

    @staticmethod
    def aggregate_scores(
        scores_dict: Dict[str, np.ndarray],
        weights: Optional[Dict[str, float]] = None,
        normalize_method: str = "robust",
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        normalized_scores = {}
        for name, scores in scores_dict.items():
            normalized_scores[name] = ScoreAggregator.robust_normalize(scores, method=normalize_method)

        if weights is None:
            weights = {name: 1.0 / len(scores_dict) for name in scores_dict}

        combined = np.zeros(len(list(scores_dict.values())[0]))
        for name, norm_scores in normalized_scores.items():
            combined += norm_scores * weights.get(name, 1.0 / len(scores_dict))

        return combined, normalized_scores

    @staticmethod
    def compute_severity(
        iso_score: np.ndarray,
        lof_score: np.ndarray,
        normalize_method: str = "robust",
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        scores_dict = {"iso": iso_score, "lof": lof_score}
        severity, normalized = ScoreAggregator.aggregate_scores(scores_dict, normalize_method=normalize_method)
        return severity, normalized


class UnsupervisedEvaluator:
    @staticmethod
    def silhouette_analysis(X: np.ndarray, labels: np.ndarray, sample_size: int = 5000) -> float:
        if len(np.unique(labels)) < 2:
            return 0.0

        if len(X) > sample_size:
            rng = np.random.RandomState(42)
            indices = rng.choice(len(X), sample_size, replace=False)
            X_sample = X[indices]
            labels_sample = labels[indices]
        else:
            X_sample = X
            labels_sample = labels

        try:
            return silhouette_score(X_sample, labels_sample)
        except Exception:
            return 0.0

    @staticmethod
    def distribution_consistency(
        scores: np.ndarray,
        expected_contamination: float,
    ) -> Dict[str, float]:
        scores = np.asarray(scores).flatten()
        threshold = np.percentile(scores, (1 - expected_contamination) * 100)

        anomalies = scores[scores >= threshold]
        normal = scores[scores < threshold]

        separation = 0.0
        if len(anomalies) > 0 and len(normal) > 0:
            normal_std = np.std(normal)
            if normal_std > 1e-9:
                separation = (np.mean(anomalies) - np.mean(normal)) / normal_std

        return {
            "threshold": float(threshold),
            "anomaly_mean": float(np.mean(anomalies)) if len(anomalies) > 0 else 0.0,
            "anomaly_std": float(np.std(anomalies)) if len(anomalies) > 0 else 0.0,
            "normal_mean": float(np.mean(normal)) if len(normal) > 0 else 0.0,
            "normal_std": float(np.std(normal)) if len(normal) > 0 else 0.0,
            "separation_ratio": float(separation),
        }

    @staticmethod
    def threshold_analysis(
        scores: np.ndarray,
        percentiles: List[float] = [90, 95, 97, 99],
    ) -> Dict[str, float]:
        scores = np.asarray(scores).flatten()
        result = {}
        for p in percentiles:
            result[f"p{int(p)}"] = float(np.percentile(scores, p))
        return result

    @staticmethod
    def evaluate_model(
        X: np.ndarray,
        labels: np.ndarray,
        scores: np.ndarray,
        expected_contamination: float = 0.02,
        model_name: str = "model",
    ) -> Dict[str, Any]:
        silhouette = UnsupervisedEvaluator.silhouette_analysis(X, labels)
        dist_stats = UnsupervisedEvaluator.distribution_consistency(scores, expected_contamination)
        threshold_stats = UnsupervisedEvaluator.threshold_analysis(scores)

        return {
            "model_name": model_name,
            "silhouette_score": float(silhouette),
            "distribution_stats": dist_stats,
            "threshold_stats": threshold_stats,
            "n_anomalies": int(np.sum(labels == 1)),
            "n_normal": int(np.sum(labels == 0)),
            "anomaly_rate": float(np.mean(labels == 1)),
        }

    @staticmethod
    def evaluate_ensemble(
        X: np.ndarray,
        votes: np.ndarray,
        severity: np.ndarray,
        vote_threshold: int = 2,
        expected_contamination: float = 0.02,
    ) -> Dict[str, Any]:
        labels = (votes >= vote_threshold).astype(int)

        silhouette = UnsupervisedEvaluator.silhouette_analysis(X, labels)
        dist_stats = UnsupervisedEvaluator.distribution_consistency(severity, expected_contamination)
        threshold_stats = UnsupervisedEvaluator.threshold_analysis(severity)

        return {
            "model_name": "ensemble",
            "vote_threshold": vote_threshold,
            "silhouette_score": float(silhouette),
            "distribution_stats": dist_stats,
            "threshold_stats": threshold_stats,
            "n_anomalies": int(np.sum(labels == 1)),
            "n_normal": int(np.sum(labels == 0)),
            "anomaly_rate": float(np.mean(labels == 1)),
            "severity_stats": {
                "min": float(np.min(severity)),
                "max": float(np.max(severity)),
                "mean": float(np.mean(severity)),
                "std": float(np.std(severity)),
                "median": float(np.median(severity)),
            },
        }


class HyperparameterTuner:
    def __init__(
        self,
        contamination_candidates: List[float] = [0.01, 0.02, 0.03, 0.05],
        iso_n_estimators_candidates: List[int] = [100, 200, 300],
        lof_n_neighbors_candidates: List[int] = [20, 35, 50],
        random_state: int = 42,
    ):
        self.contamination_candidates = contamination_candidates
        self.iso_n_estimators_candidates = iso_n_estimators_candidates
        self.lof_n_neighbors_candidates = lof_n_neighbors_candidates
        self.random_state = random_state

    def tune(
        self,
        df: pd.DataFrame,
        numeric_features: List[str],
        categorical_features: List[str],
        rolling_windows: List[int] = [7],
        evaluation_metric: str = "silhouette",
    ) -> Dict[str, Any]:
        best_score = -np.inf
        best_params = {}
        all_results = []

        for contamination in self.contamination_candidates:
            for iso_n_est in self.iso_n_estimators_candidates:
                for lof_n_neighbors in self.lof_n_neighbors_candidates:
                    try:
                        pipeline = EndToEndAnomalyPipeline(
                            numeric_features=numeric_features,
                            categorical_features=categorical_features,
                            rolling_windows=rolling_windows,
                            contamination=contamination,
                            random_state=self.random_state,
                            iso_n_estimators=iso_n_est,
                            lof_n_neighbors=lof_n_neighbors,
                        )

                        result = pipeline.fit_predict(df)
                        predictions = result["predictions"]
                        X = result["X_transformed"]

                        iso_eval = UnsupervisedEvaluator.evaluate_model(
                            X, predictions["iso_label"], predictions["iso_score"],
                            expected_contamination=contamination, model_name="isolation_forest"
                        )
                        lof_eval = UnsupervisedEvaluator.evaluate_model(
                            X, predictions["lof_label"], predictions["lof_score"],
                            expected_contamination=contamination, model_name="local_outlier_factor"
                        )

                        if evaluation_metric == "silhouette":
                            score = (iso_eval["silhouette_score"] + lof_eval["silhouette_score"]) / 2
                        elif evaluation_metric == "separation":
                            score = (
                                iso_eval["distribution_stats"]["separation_ratio"] +
                                lof_eval["distribution_stats"]["separation_ratio"]
                            ) / 2
                        else:
                            score = (iso_eval["silhouette_score"] + lof_eval["silhouette_score"]) / 2

                        params = {
                            "contamination": contamination,
                            "iso_n_estimators": iso_n_est,
                            "lof_n_neighbors": lof_n_neighbors,
                        }

                        all_results.append({
                            "params": params,
                            "score": score,
                            "iso_eval": iso_eval,
                            "lof_eval": lof_eval,
                        })

                        if score > best_score:
                            best_score = score
                            best_params = params

                    except Exception as e:
                        warnings.warn(f"Failed for params: {e}")
                        continue

        return {
            "best_params": best_params,
            "best_score": best_score,
            "all_results": all_results,
            "evaluation_metric": evaluation_metric,
        }


class ModelConfig:
    DEFAULT_CONFIG = {
        "contamination": 0.02,
        "random_state": 42,
        "iso_n_estimators": 300,
        "lof_n_neighbors": 35,
        "rolling_windows": [7],
        "numeric_features": None,
        "categorical_features": None,
        "score_normalization": "robust",
        "vote_threshold": 2,
        "amount_min_threshold": -1000,
    }

    def __init__(self, **kwargs):
        self.config = {**self.DEFAULT_CONFIG, **kwargs}

    def get(self, key: str, default: Any = None) -> Any:
        return self.config.get(key, default)

    def update(self, **kwargs) -> "ModelConfig":
        self.config.update(kwargs)
        return self

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ModelConfig":
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        return self.config.copy()


def create_anomaly_pipeline(config: Optional[ModelConfig] = None) -> EndToEndAnomalyPipeline:
    if config is None:
        config = ModelConfig()

    return EndToEndAnomalyPipeline(
        numeric_features=config.get("numeric_features"),
        categorical_features=config.get("categorical_features"),
        rolling_windows=config.get("rolling_windows"),
        contamination=config.get("contamination"),
        random_state=config.get("random_state"),
        iso_n_estimators=config.get("iso_n_estimators"),
        lof_n_neighbors=config.get("lof_n_neighbors"),
        amount_min_threshold=config.get("amount_min_threshold"),
    )
