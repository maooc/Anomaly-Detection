"""
实时推理脚本 - 对新样本执行异常检测

该脚本演示如何：
1. 加载预训练的模型和预处理Pipeline
2. 对新数据进行异常检测（支持批量和单条）
"""

import argparse
import pickle
import pandas as pd
import os

from utils import ModelPersistence, RealTimeInferencePipeline


def main():
    ap = argparse.ArgumentParser(description="实时异常检测推理")
    ap.add_argument("--input", required=True, help="输入数据文件路径")
    ap.add_argument("--model-path", default="outputs/anomaly_detector.pkl", help="模型文件路径")
    ap.add_argument("--pipeline-path", default="outputs/preprocessing_pipeline.pkl", help="预处理Pipeline路径")
    ap.add_argument("--output", default="outputs/inference_results.csv", help="输出结果路径")
    ap.add_argument("--votes-threshold", type=int, default=2, help="投票阈值")
    args = ap.parse_args()

    # 检查文件是否存在
    if not os.path.exists(args.model_path):
        print(f"[ERROR] 模型文件不存在: {args.model_path}")
        print("[INFO] 请先运行 train_and_save.py 训练模型")
        return

    # 加载模型
    print("[INFO] 正在加载模型...")
    detector = ModelPersistence.load_model(args.model_path)

    # 加载预处理Pipeline
    preprocessing_pipeline = None
    if os.path.exists(args.pipeline_path):
        with open(args.pipeline_path, 'rb') as f:
            preprocessing_pipeline = pickle.load(f)
        print("[INFO] 预处理Pipeline已加载")

    # 创建推理Pipeline
    inference_pipeline = RealTimeInferencePipeline(detector, preprocessing_pipeline)

    # 加载新数据
    print(f"[INFO] 正在加载数据: {args.input}")
    df = pd.read_csv(args.input, parse_dates=["date"])
    print(f"[INFO] 加载了 {len(df):,} 条记录")

    # 执行推理
    print("[INFO] 正在执行异常检测...")
    results = inference_pipeline.predict(df)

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


if __name__ == "__main__":
    main()
