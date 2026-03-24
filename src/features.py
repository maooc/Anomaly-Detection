import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class DateTimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """从日期特征中提取时间相关特征"""

    def __init__(self, date_column='date'):
        self.date_column = date_column

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if self.date_column in X.columns:
            X['dayofweek'] = X[self.date_column].dt.dayofweek
            X['month'] = X[self.date_column].dt.month
            X['day'] = X[self.date_column].dt.day
            X['is_weekend'] = (X['dayofweek'] >= 5).astype(int)
        return X


class RollingStatisticsExtractor(BaseEstimator, TransformerMixin):
    """计算滚动统计特征（按客户分组）"""

    def __init__(self, group_column='customer_id', target_column='amount',
                 windows=[7, 14, 30], min_periods=1):
        self.group_column = group_column
        self.target_column = target_column
        self.windows = windows
        self.min_periods = min_periods

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X = X.sort_values([self.group_column, 'date'])

        for window in self.windows:
            # 滚动均值
            X[f'roll_mean_{window}'] = X.groupby(self.group_column)[self.target_column].transform(
                lambda s: s.rolling(window, min_periods=self.min_periods).mean()
            )
            # 滚动标准差
            X[f'roll_std_{window}'] = X.groupby(self.group_column)[self.target_column].transform(
                lambda s: s.rolling(window, min_periods=self.min_periods).std()
            ).fillna(0.0)
            # Z-score
            X[f'zscore_{window}'] = (X[self.target_column] - X[f'roll_mean_{window}']) / \
                                    X[f'roll_std_{window}'].replace(0, 1e-9)
            # 滚动最大值和最小值
            X[f'roll_max_{window}'] = X.groupby(self.group_column)[self.target_column].transform(
                lambda s: s.rolling(window, min_periods=self.min_periods).max()
            )
            X[f'roll_min_{window}'] = X.groupby(self.group_column)[self.target_column].transform(
                lambda s: s.rolling(window, min_periods=self.min_periods).min()
            )
            # 与滚动均值的比率
            X[f'amount_to_mean_ratio_{window}'] = X[self.target_column] / X[f'roll_mean_{window}'].replace(0, 1e-9)

        return X


class CustomerBehaviorExtractor(BaseEstimator, TransformerMixin):
    """提取客户行为统计特征"""

    def __init__(self, group_column='customer_id', target_column='amount'):
        self.group_column = group_column
        self.target_column = target_column
        self.customer_stats_ = None

    def fit(self, X, y=None):
        self.customer_stats_ = X.groupby(self.group_column)[self.target_column].agg([
            'mean', 'std', 'median', 'count'
        ]).rename(columns={
            'mean': 'cust_hist_mean',
            'std': 'cust_hist_std',
            'median': 'cust_hist_median',
            'count': 'cust_tx_count'
        })
        self.customer_stats_['cust_hist_std'] = self.customer_stats_['cust_hist_std'].fillna(0)
        return self

    def transform(self, X):
        X = X.copy()
        X = X.merge(self.customer_stats_, left_on=self.group_column, right_index=True, how='left')
        X['amount_vs_cust_mean'] = (X[self.target_column] - X['cust_hist_mean']) / \
                                    X['cust_hist_std'].replace(0, 1e-9)
        return X


class CategoryStatsExtractor(BaseEstimator, TransformerMixin):
    """提取类别统计特征"""

    def __init__(self, cat_column='category', target_column='amount'):
        self.cat_column = cat_column
        self.target_column = target_column
        self.category_stats_ = None

    def fit(self, X, y=None):
        self.category_stats_ = X.groupby(self.cat_column)[self.target_column].agg([
            'mean', 'std'
        ]).rename(columns={
            'mean': 'cat_mean',
            'std': 'cat_std'
        })
        self.category_stats_['cat_std'] = self.category_stats_['cat_std'].fillna(0)
        return self

    def transform(self, X):
        X = X.copy()
        X = X.merge(self.category_stats_, left_on=self.cat_column, right_index=True, how='left')
        X['amount_vs_cat_mean'] = (X[self.target_column] - X['cat_mean']) / \
                                   X['cat_std'].replace(0, 1e-9)
        return X


class DataCleaner(BaseEstimator, TransformerMixin):
    """数据清洗"""

    def __init__(self, id_column='tx_id', amount_column='amount', min_amount=-1000):
        self.id_column = id_column
        self.amount_column = amount_column
        self.min_amount = min_amount

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X = X.drop_duplicates(subset=[self.id_column])
        X = X[X[self.amount_column] > self.min_amount]
        return X


def create_feature_pipeline(numeric_features, categorical_features):
    """
    创建特征工程Pipeline

    Args:
        numeric_features: 数值特征列表
        categorical_features: 类别特征列表

    Returns:
        sklearn Pipeline对象
    """
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )

    return preprocessor


def get_feature_columns():
    """获取用于模型训练的特征列列表"""
    base_features = [
        'amount', 'dayofweek', 'month', 'day', 'is_weekend',
        'roll_mean_7', 'roll_std_7', 'zscore_7', 'roll_max_7', 'roll_min_7', 'amount_to_mean_ratio_7',
        'roll_mean_14', 'roll_std_14', 'zscore_14', 'roll_max_14', 'roll_min_14', 'amount_to_mean_ratio_14',
        'roll_mean_30', 'roll_std_30', 'zscore_30', 'roll_max_30', 'roll_min_30', 'amount_to_mean_ratio_30',
        'cust_hist_mean', 'cust_hist_std', 'cust_hist_median', 'cust_tx_count', 'amount_vs_cust_mean',
        'cat_mean', 'cat_std', 'amount_vs_cat_mean'
    ]
    return base_features
