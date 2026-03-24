import pandas as pd
import numpy as np
import pickle
import os
from typing import Optional

from features import (
    DataCleaner,
    DateTimeFeatureExtractor,
    RollingStatisticsExtractor,
    CustomerBehaviorExtractor,
    CategoryStatsExtractor
)
from models import AnomalyDetector, AnomalyDetectionConfig


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    数据清洗（向后兼容）

    建议使用 DataCleaner transformer 替代
    """
    cleaner = DataCleaner(id_column='tx_id', amount_column='amount', min_amount=-1000)
    return cleaner.fit_transform(df)


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    特征工程（向后兼容）

    建议使用完整的 preprocessing Pipeline 替代
    """
    pipeline_steps = [
        ('cleaner', DataCleaner(id_column='tx_id', amount_column='amount', min_amount=-1000)),
        ('datetime_extractor', DateTimeFeatureExtractor(date_column='date')),
        ('rolling_stats', RollingStatisticsExtractor(
            group_column='customer_id',
            target_column='amount',
            windows=[7],
            min_periods=1
        ))
    ]

    df = pipeline_steps[0][1].fit_transform(df)
    df = pipeline_steps[1][1].fit_transform(df)
    df = pipeline_steps[2][1].fit_transform(df)

    return df


def zscore_flags(df: pd.DataFrame, th: float = 3.5) -> pd.Series:
    """
    Z-score 异常标记（向后兼容）

    Args:
        df: DataFrame
        th: Z-score阈值

    Returns:
        布尔Series表示是否为异常
    """
    zscore_col = 'zscore_7' if 'zscore_7' in df.columns else None
    if zscore_col:
        return (df[zscore_col].abs() >= th) | (df["amount"] <= 0)
    return pd.Series([False] * len(df), index=df.index)


class ModelPersistence:
    """模型持久化管理"""

    @staticmethod
    def save_model(detector: AnomalyDetector, filepath: str):
        """保存训练好的模型"""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'detector': detector,
                'feature_cols': detector.feature_cols_,
                'config': detector.config
            }, f)
        print(f"[INFO] 模型已保存至: {filepath}")

    @staticmethod
    def load_model(filepath: str) -> AnomalyDetector:
        """加载训练好的模型"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        print(f"[INFO] 模型已从 {filepath} 加载")
        return data['detector']


class RealTimeInferencePipeline:
    """实时推理Pipeline - 支持新样本的异常检测"""

    def __init__(self, detector: AnomalyDetector, preprocessing_pipeline=None):
        self.detector = detector
        self.preprocessing_pipeline = preprocessing_pipeline

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        对新样本进行异常检测

        Args:
            df: 输入数据DataFrame

        Returns:
            包含预测结果的DataFrame
        """
        # 应用预处理
        if self.preprocessing_pipeline:
            df_processed = self.preprocessing_pipeline.transform(df)
        else:
            df_processed = df

        # 异常检测预测
        predictions = self.detector.predict(df_processed)

        # 构建结果
        result = df.copy()
        result["iso_label"] = (predictions['iso_label'] == -1).astype(int)
        result["lof_label"] = (predictions['lof_label'] == -1).astype(int)
        result["zscore_label"] = predictions['zscore_label']
        result["votes"] = predictions['votes']
        result["severity"] = predictions['severity']
        result["iso_score"] = predictions['iso_score']
        result["lof_score"] = predictions['lof_score']
        result["zscore_score"] = predictions['zscore_score']
        result["is_anomaly"] = predictions['votes'] >= 2

        return result

    def predict_single(self, tx_id: str, date, customer_id: int,
                       category: str, amount: float) -> dict:
        """
        对单条记录进行异常检测

        Args:
            tx_id: 交易ID
            date: 交易日期
            customer_id: 客户ID
            category: 类别
            amount: 金额

        Returns:
            预测结果字典
        """
        df = pd.DataFrame([{
            'tx_id': tx_id,
            'date': pd.to_datetime(date),
            'customer_id': customer_id,
            'category': category,
            'amount': amount
        }])

        result = self.predict(df)
        return result.iloc[0].to_dict()
