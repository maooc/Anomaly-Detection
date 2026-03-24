import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder


class DataCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df = df.drop_duplicates(subset=["tx_id"]).copy()
        df = df[df["amount"] > -1000].copy()
        return df


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        df["dayofweek"] = df["date"].dt.dayofweek
        df["month"] = df["date"].dt.month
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


class UnifiedPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, include_rolling_features=True):
        self.include_rolling_features = include_rolling_features
        self.scaler = StandardScaler()
        self.onehot = OneHotEncoder(sparse_output=False, drop="first")
        self.cleaner = DataCleaner()
        self.engineer = FeatureEngineer()
        self._is_fitted = False
        self._get_feature_names()
        
    def _get_feature_names(self):
        self.numeric_features = ["amount", "dayofweek", "month", "zscore_7"]
        if self.include_rolling_features:
            self.numeric_features.extend(["roll_mean_7", "roll_std_7", "amount_to_mean_ratio"])
        self.categorical_features = ["category"]
        
    def fit(self, X, y=None):
        if isinstance(X, np.ndarray):
            raise ValueError("Input must be a DataFrame, not numpy array")
            
        df_clean = self.cleaner.fit_transform(X)
        df_eng = self.engineer.fit_transform(df_clean)
        
        self.scaler.fit(df_eng[self.numeric_features])
        self.onehot.fit(df_eng[self.categorical_features])
        self._is_fitted = True
        return self
            
    def transform(self, X):
        if isinstance(X, np.ndarray):
            raise ValueError("Input must be a DataFrame, not numpy array")
            
        df_clean = self.cleaner.transform(X)
        df_eng = self.engineer.transform(df_clean)
        
        if self._is_fitted:
            num_scaled = self.scaler.transform(df_eng[self.numeric_features])
            cat_encoded = self.onehot.transform(df_eng[self.categorical_features])
            return np.hstack([num_scaled, cat_encoded])
        else:
            raise ValueError("Model not fitted. Call fit() first.")
    
    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)
    
    def transform_with_dataframe(self, X):
        df_clean = self.cleaner.transform(X)
        df_eng = self.engineer.transform(df_clean)
        
        if self._is_fitted:
            num_scaled = self.scaler.transform(df_eng[self.numeric_features])
            cat_encoded = self.onehot.transform(df_eng[self.categorical_features])
            return df_eng, np.hstack([num_scaled, cat_encoded])
        else:
            raise ValueError("Model not fitted. Call fit() first.")


class ZScoreFlagger(BaseEstimator, TransformerMixin):
    def __init__(self, th=3.5):
        self.th = th

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            flags = (X["zscore_7"].abs() >= self.th) | (X["amount"] <= 0)
        else:
            raise ValueError("Input must be a DataFrame")
        return flags.astype(int).values


def create_preprocessing_pipeline(include_rolling_features=True):
    preprocessor = UnifiedPreprocessor(
        include_rolling_features=include_rolling_features
    )
    return preprocessor, preprocessor


def get_feature_names(include_rolling_features=True):
    numeric_features = ["amount", "dayofweek", "month", "zscore_7"]
    if include_rolling_features:
        numeric_features.extend(["roll_mean_7", "roll_std_7", "amount_to_mean_ratio"])

    categories = ["Electronics", "Home", "Beauty", "Toys", "Grocery"]
    cat_features = [f"category_{cat}" for cat in categories[1:]]

    return numeric_features + cat_features