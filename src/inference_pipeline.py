"""
实时推理脚本 - 使用统一端到端 Pipeline

该脚本演示如何加载预训练的统一 Pipeline 并对新数据进行推理，
确保训练与推理阶段的数据变换完全一致。
"""

import argparse
import os
import pandas as pd
import numpy as np
from typing import Optional

from unified_pipeline import UnifiedAnomalyDetectionPipeline


def main():
    ap = argparse.ArgumentParser(description="统一端到端异常检测推理")
    ap.add_argument("--input", required=True, help="输入数据文件路径")
    ap.add_argument("--model-path", required=True, help="预训练模型路径")
    ap.add_argument("--output", default="outputs/inference_results.csv", help="输出结果路径")
    ap.add_argument("--votes-threshold", type=int, default=2, help="投票阈值")
    args = ap.parse_args()

    # 检查模型文件
    if not os.path.exists(args.model_path):
        print(f"[ERROR] 模型文件不存在: {args.model_path}")
        print("[INFO] 请先使用 detect_anomalies.py --save-model 训练并保存模型")
        return

    # 加载统一端到端 Pipeline
    print(f"[INFO] 正在加载统一端到端 Pipeline: {args.model_path}")
    pipeline = UnifiedAnomalyDetectionPipeline.load(args.model_path)
    print("[INFO] Pipeline 加载成功")
    print(f"[INFO] Pipeline 已训练: {pipeline.is_fitted_}")

    # 加载新数据
    print(f"[INFO] 正在加载数据: {args.input}")
    df = pd.read_csv(args.input, parse_dates=["date"])
    print(f"[INFO] 加载了 {len(df):,} 条记录")

    # 执行推理（使用与训练完全相同的预处理流程）
    print("[INFO] 正在执行异常检测推理...")
    predictions = pipeline.predict(df)

    # 构建结果 DataFrame
    results = df.copy()
    results["iso_label"] = (predictions['iso_label'] == -1).astype(int)
    results["lof_label"] = (predictions['lof_label'] == -1).astype(int)
    results["zscore_label"] = (predictions['zscore_label'] == -1).astype(int)
    results["votes"] = predictions['votes']
    results["severity"] = predictions['severity']
    results["iso_score"] = predictions['iso_score']
    results["lof_score"] = predictions['lof_score']
    results["zscore_score"] = predictions['zscore_score']
    results["is_anomaly"] = predictions['is_anomaly']

    # 统计结果
    n_anomalies = results["is_anomaly"].sum()
    print(f"\n[RESULT] 检测结果:")
    print(f"  - 总记录数: {len(results):,}")
    print(f"  - 异常记录数: {n_anomalies:,} ({n_anomalies/len(results)*100:.2f}%)")
    print(f"  - 正常记录数: {len(results) - n_anomalies:,}")

    # 显示投票分布
    print(f"\n投票分布:")
    vote_counts = results["votes"].value_counts().sort_index()
    for votes, count in vote_counts.items():
        print(f"  - {votes} 票: {count:,} 条 ({count/len(results)*100:.2f}%)")

    # 保存结果
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"\n[INFO] 结果已保存至: {args.output}")

    # 显示部分异常样本
    anomalies = results[results["is_anomaly"]].sort_values("severity", ascending=False)
    if len(anomalies) > 0:
        print(f"\n[TOP 5 异常样本]:")
        display_cols = ["tx_id", "date", "customer_id", "category", "amount",
                       "votes", "severity", "iso_score", "lof_score"]
        available_cols = [col for col in display_cols if col in anomalies.columns]
        print(anomalies[available_cols].head().to_string(index=False))


def inference_single_transaction(
    model_path: str,
    tx_id: str,
    date: str,
    customer_id: int,
    category: str,
    amount: float
) -> dict:
    """
    对单条交易记录进行异常检测
    
    Args:
        model_path: 模型文件路径
        tx_id: 交易ID
        date: 交易日期
        customer_id: 客户ID
        category: 类别
        amount: 金额
        
    Returns:
        预测结果字典
    """
    pipeline = UnifiedAnomalyDetectionPipeline.load(model_path)
    
    df = pd.DataFrame([{
        'tx_id': tx_id,
        'date': pd.to_datetime(date),
        'customer_id': customer_id,
        'category': category,
        'amount': amount
    }])
    
    predictions = pipeline.predict(df)
    
    result = {
        'tx_id': tx_id,
        'is_anomaly': bool(predictions['is_anomaly'][0]),
        'votes': int(predictions['votes'][0]),
        'severity': float(predictions['severity'][0]),
        'iso_score': float(predictions['iso_score'][0]),
        'lof_score': float(predictions['lof_score'][0]),
        'zscore_score': float(predictions['zscore_score'][0]),
        'iso_label': int(predictions['iso_label'][0] == -1),
        'lof_label': int(predictions['lof_label'][0] == -1),
        'zscore_label': int(predictions['zscore_label'][0] == -1)
    }
    
    return result


if __name__ == "__main__":
    main()
