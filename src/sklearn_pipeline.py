import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer


class DataCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        
        df = X.copy()
        if "tx_id" in df.columns:
            df = df.drop_duplicates(subset=["tx_id"]).copy()
        if "amount" in df.columns:
            df = df[df["amount"] > -1000].copy()
        return df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
            
        df = X.copy()
        
        if "date" in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df["date"]):
                df["date"] = pd.to_datetime(df["date"])
            df["dayofweek"] = df["date"].dt.dayofweek
            df["month"] = df["date"].dt.month
        
        if all(col in df.columns for col in ["customer_id", "date", "amount"]):
            df = df.sort_values(["customer_id", "date"])
            df["roll_mean_7"] = df.groupby("customer_id")["amount"].transform(
                lambda s: s.rolling(7, min_periods=1).mean()
            )
            df["roll_std_7"] = df.groupby("customer_id")["amount"].transform(
                lambda s: s.rolling(7, min_periods=1).std()
            ).fillna(0.0)
            df["zscore_7"] = (df["amount"] - df["roll_mean_7"]) / df["roll_std_7"].replace(
                0, 1e-9
            )
            df["amount_to_mean_ratio"] = df["amount"] / df["roll_mean_7"].replace(0, 1e-9)
        
        return df


class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.columns]
        raise ValueError("Input must be a pandas DataFrame")


class ToNumpy(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.values
        return X


def create_sklearn_preprocessing_pipeline(include_rolling_features=True):
    numeric_features = ["amount", "dayofweek", "month", "zscore_7"]
    if include_rolling_features:
        numeric_features.extend(["roll_mean_7", "roll_std_7", "amount_to_mean_ratio"])
    categorical_features = ["category"]

    # 数值特征 Pipeline
    numeric_pipeline = Pipeline([
        ("selector", FeatureSelector(numeric_features)),
        ("to_numpy", ToNumpy()),
        ("scaler", StandardScaler()),
    ])

    # 类别特征 Pipeline
    categorical_pipeline = Pipeline([
        ("selector", FeatureSelector(categorical_features)),
        ("onehot", OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore")),
    ])

    # 使用 FeatureUnion 合并
    feature_union = FeatureUnion([
        ("numeric", numeric_pipeline),
        ("categorical", categorical_pipeline),
    ])

    # 完整的预处理 Pipeline
    full_preprocessing = Pipeline([
        ("cleaner", DataCleaner()),
        ("engineer", FeatureEngineer()),
        ("features", feature_union),
    ])

    # 单独的特征工程 Pipeline (用于调试)
    feature_engineering = Pipeline([
        ("cleaner", DataCleaner()),
        ("engineer", FeatureEngineer()),
    ])

    return full_preprocessing, feature_engineering


def create_end_to_end_pipeline(model, include_rolling_features=True):
    preprocessing, feature_engineering = create_sklearn_preprocessing_pipeline(
        include_rolling_features=include_rolling_features
    )

    end_to_end_pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("model", model),
    ])

    return end_to_end_pipeline, preprocessing, feature_engineering


def get_feature_names(include_rolling_features=True):
    numeric_features = ["amount", "dayofweek", "month", "zscore_7"]
    if include_rolling_features:
        numeric_features.extend(["roll_mean_7", "roll_std_7", "amount_to_mean_ratio"])

    categories = ["Electronics", "Home", "Beauty", "Toys", "Grocery"]
    cat_features = [f"category_{cat}" for cat in categories[1:]]

    return numeric_features + cat_features