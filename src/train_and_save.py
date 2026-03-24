"""
训练并保存异常检测模型

该脚本演示如何：
1. 加载数据并执行特征工程
2. 训练异常检测模型
3. 保存模型以供后续推理使用
"""

import argparse
import os
import pickle
import pandas as pd
from sklearn.pipeline import Pipeline

from features import (
    DataCleaner,
    DateTimeFeatureExtractor,
    RollingStatisticsExtractor,
    CustomerBehaviorExtractor,
    CategoryStatsExtractor,
    get_feature_columns
)
from models import AnomalyDetector, AnomalyDetectionConfig
from utils import ModelPersistence


def create_preprocessing_pipeline() -> Pipeline:
    """创建数据预处理Pipeline"""
    return Pipeline(steps=[
        ('cleaner', DataCleaner(id_column='tx_id', amount_column='amount', min_amount=-1000)),
        ('datetime_extractor', DateTimeFeatureExtractor(date_column='date')),
        ('rolling_stats', RollingStatisticsExtractor(
            group_column='customer_id',
            target_column='amount',
            windows=[7, 14, 30],
            min_periods=1
        )),
        ('customer_behavior', CustomerBehaviorExtractor(
            group_column='customer_id',
            target_column='amount'
        )),
        ('category_stats', CategoryStatsExtractor(
            cat_column='category',
            target_column='amount'
        ))
    ])


def main():
    ap = argparse.ArgumentParser(description="训练并保存异常检测模型")
    ap.add_argument("--input", required=True, help="训练数据文件路径")
    ap.add_argument("--model-output", default="outputs/anomaly_detector.pkl", help="模型保存路径")
    ap.add_argument("--pipeline-output", default="outputs/preprocessing_pipeline.pkl", help="Pipeline保存路径")
    ap.add_argument("--contamination", type=float, default=0.02, help="预期异常比例")
    ap.add_argument("--random-state", type=int, default=42, help="随机种子")
    ap.add_argument("--iso-n-estimators", type=int, default=300, help="Isolation Forest树数量")
    ap.add_argument("--lof-n-neighbors", type=int, default=35, help="LOF邻居数量")
    args = ap.parse_args()

    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.model_output), exist_ok=True)

    print("[INFO] 正在加载数据...")
    df = pd.read_csv(args.input, parse_dates=["date"])
    print(f"[INFO] 加载了 {len(df):,} 条记录")

    print("[INFO] 正在执行特征工程...")
    preprocessing_pipeline = create_preprocessing_pipeline()
    df_processed = preprocessing_pipeline.fit_transform(df)
    print(f"[INFO] 特征工程完成，处理后数据量: {len(df_processed):,}")

    # 创建模型配置
    config = AnomalyDetectionConfig(
        contamination=args.contamination,
        random_state=args.random_state,
        iso_n_estimators=args.iso_n_estimators,
        lof_n_neighbors=args.lof_n_neighbors
    )

    print("[INFO] 正在训练异常检测模型...")
    feature_cols = [col for col in get_feature_columns() if col in df_processed.columns]
    print(f"[INFO] 使用 {len(feature_cols)} 个特征")

    detector = AnomalyDetector(config=config)
    detector.fit(df_processed, feature_cols)

    # 保存模型
    ModelPersistence.save_model(detector, args.model_output)

    # 保存预处理Pipeline
    with open(args.pipeline_output, 'wb') as f:
        pickle.dump(preprocessing_pipeline, f)
    print(f"[INFO] 预处理Pipeline已保存至: {args.pipeline_output}")

    # 测试推理
    print("[INFO] 测试模型推理...")
    predictions = detector.predict(df_processed.head(10))
    print(f"[INFO] 测试完成，检测到 {sum(predictions['votes'] >= 2)} 个异常")

    print("\n[OK] 模型训练完成并保存!")


if __name__ == "__main__":
    main()
