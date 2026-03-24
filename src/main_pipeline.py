#!/usr/bin/env python
"""
端到端异常检测 Pipeline 主入口脚本

基于 sklearn.pipeline.Pipeline 的统一架构，实现从原始数据输入到异常检测输出的完整链路。
所有数据变换、特征工程、模型训练与推理均在同一条 Pipeline 中完成，确保训练与推理阶段
的数据变换完全一致。

运行方式:
    python src/main_pipeline.py --input data/transactions.csv --outdir outputs_final
"""

import argparse
import json
import os
import sys
import warnings
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd

# 添加 src 路径
sys.path.insert(0, "src")

from sklearn_pipeline import create_end_to_end_pipeline, get_feature_names
from ensemble_estimator import (
    AnomalyEnsembleEstimator,
    VotingMechanism,
    ThresholdAnalyzer,
)
from evaluation import UnsupervisedEvaluator


def load_and_prepare_data(input_path: str) -> pd.DataFrame:
    """加载并准备输入数据"""
    print(f"加载数据: {input_path}")
    df = pd.read_csv(input_path, parse_dates=["date"])
    print(f"✓ 数据加载完成，共 {len(df)} 条记录")
    return df


def run_end_to_end_detection(
    df: pd.DataFrame,
    output_dir: str = "outputs_final",
    include_rolling_features: bool = True,
    n_neighbors: int = 35,
    n_estimators: int = 300,
    contamination: float = 0.02,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    端到端异常检测 Pipeline 执行入口

    所有数据变换、特征工程、标准化、编码、模型训练与推理均在同一条 Pipeline 中完成，
    确保训练与推理阶段的数据变换完全一致。
    """
    os.makedirs(output_dir, exist_ok=True)
    results: Dict[str, Any] = {}

    print("\n" + "=" * 70)
    print("1. 构建端到端 sklearn Pipeline")
    print("=" * 70)

    # 创建模型估计器
    model = AnomalyEnsembleEstimator(
        n_neighbors=n_neighbors,
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        novelty=True,  # 启用 Novelty Detection，支持新样本推理
    )

    # 创建完整的端到端 Pipeline - 从原始 DataFrame 输入到模型输出
    full_pipeline, preprocessing, feature_engineering = create_end_to_end_pipeline(
        model=model, include_rolling_features=include_rolling_features
    )

    print("✓ Pipeline 构建完成")
    print("  结构: 原始输入 -> 数据清洗 -> 特征工程 -> 标准化 -> OneHot编码 -> 模型训练/推理")
    print(f"  包含滚动特征: {include_rolling_features}")
    print(f"  LOF Novelty Detection: {model.novelty} (支持新样本推理)")

    print("\n" + "=" * 70)
    print("2. Pipeline 训练 (fit)")
    print("=" * 70)

    # 训练 Pipeline - 一次性完成所有数据变换与模型训练
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full_pipeline.fit(df)

    print("✓ Pipeline 训练完成")
    print("  数据清洗、特征工程、标准化、编码、模型训练已全部完成")

    print("\n" + "=" * 70)
    print("3. Pipeline 推理 (predict/decision_function)")
    print("=" * 70)

    # 推理阶段 - 使用与训练完全相同的变换链路
    labels_dict = full_pipeline.predict(df)
    scores_dict = full_pipeline.decision_function(df)

    print("✓ 推理完成，使用与训练完全相同的变换链路")
    for name, label in labels_dict.items():
        print(f"  {name}: 检测到 {sum(label)} 个异常 ({sum(label)/len(label):.2%})")

    print("\n" + "=" * 70)
    print("4. 验证特征完整性")
    print("=" * 70)

    # 验证特征工程输出
    df_eng = feature_engineering.transform(df)
    X_preprocessed = preprocessing.transform(df)

    feature_names = get_feature_names(include_rolling_features=include_rolling_features)
    print(f"✓ 原始数据形状: {df.shape}")
    print(f"✓ 特征工程后形状: {df_eng.shape}")
    print(f"✓ 最终入模维度: {X_preprocessed.shape}")
    print(f"✓ 入模特征: {feature_names}")
    print(f"✓ 滚动特征 roll_mean_7 入模: {'roll_mean_7' in df_eng.columns}")
    print(f"✓ 滚动特征 roll_std_7 入模: {'roll_std_7' in df_eng.columns}")
    print(f"✓ amount_to_mean_ratio 入模: {'amount_to_mean_ratio' in df_eng.columns}")
    print(f"✓ 标准化验证 (amount列): 均值={X_preprocessed[:, 0].mean():.4f}, 标准差={X_preprocessed[:, 0].std():.4f}")

    print("\n" + "=" * 70)
    print("5. Novelty Detection 验证 (新样本推理)")
    print("=" * 70)

    # 模拟新样本到达 - 测试 Pipeline 对新数据的推理能力
    if len(df) > 2000:
        new_samples = df.iloc[-1000:].copy()
        # 使用同一 Pipeline 对新样本进行推理
        new_labels = full_pipeline.predict(new_samples)
        new_scores = full_pipeline.decision_function(new_samples)

        print("✓ 新样本推理能力验证成功")
        print(f"  新样本数量: {len(new_samples)} 条")
        for name, label in new_labels.items():
            print(f"  {name}: 检测到 {sum(label)} 个异常 ({sum(label)/len(label):.2%})")

        results["novelty_detection"] = {
            "new_samples_count": len(new_samples),
            "anomalies_detected": {k: int(sum(v)) for k, v in new_labels.items()},
            "novelty_enabled": True,
        }
    else:
        print("  跳过: 数据量不足")

    print("\n" + "=" * 70)
    print("6. 投票集成与分数归一化")
    print("=" * 70)

    # 硬投票
    hard_votes = VotingMechanism.hard_voting(labels_dict, threshold=2)
    severity = VotingMechanism.compute_severity(scores_dict)

    # 动态阈值分析
    threshold_analyzer = ThresholdAnalyzer(severity)
    dynamic_threshold = threshold_analyzer.get_threshold("percentile", percentile=95)

    print(f"✓ 多模型分数归一化验证 (范围 [0,1]):")
    for name, score in scores_dict.items():
        print(f"  {name}: [{score.min():.4f}, {score.max():.4f}]")
    print(f"✓ 动态阈值 (95th 百分位): {dynamic_threshold:.4f}")
    print(f"✓ 最终集成异常数 (>=2票): {sum(hard_votes)} ({sum(hard_votes)/len(hard_votes):.2%})")

    print("\n" + "=" * 70)
    print("7. 无监督评估指标计算")
    print("=" * 70)

    eval_results = {}
    X_eval = preprocessing.transform(df)

    # 单模型评估
    for model_name, label in labels_dict.items():
        evaluator = UnsupervisedEvaluator(X_eval, labels=label, scores=scores_dict[model_name])
        report = evaluator.get_full_report()
        eval_results[model_name] = report
        if "clustering_metrics" in report:
            cm = report["clustering_metrics"]
            print(f"  {model_name}:")
            print(f"    Silhouette Score: {cm.get('silhouette_score', np.nan):.4f}")
            print(f"    Calinski-Harabasz: {cm.get('calinski_harabasz_score', np.nan):.2f}")

    # 集成结果评估
    ensemble_evaluator = UnsupervisedEvaluator(X_eval, labels=hard_votes, scores=severity)
    ensemble_report = ensemble_evaluator.get_full_report()
    eval_results["ensemble"] = ensemble_report

    if "clustering_metrics" in ensemble_report:
        cm = ensemble_report["clustering_metrics"]
        print(f"  集成结果:")
        print(f"    Silhouette Score: {cm.get('silhouette_score', np.nan):.4f}")
        print(f"    Calinski-Harabasz: {cm.get('calinski_harabasz_score', np.nan):.2f}")
        print(f"    Davies-Bouldin: {cm.get('davies_bouldin_score', np.nan):.4f}")

    print("\n" + "=" * 70)
    print("8. 结果输出")
    print("=" * 70)

    # 构建结果 DataFrame
    output_df = df.copy()

    # 添加各模型检测结果
    for name, label in labels_dict.items():
        output_df[f"label_{name}"] = label

    for name, score in scores_dict.items():
        output_df[f"score_{name}"] = score

    output_df["votes"] = sum(labels_dict.values())
    output_df["is_anomaly"] = hard_votes
    output_df["anomaly_severity"] = severity

    # 筛选异常
    anomalies = output_df[output_df["is_anomaly"] == 1].copy()

    # 保存结果
    output_df.to_csv(os.path.join(output_dir, "all_transactions.csv"), index=False, encoding="utf-8")
    anomalies.to_csv(os.path.join(output_dir, "anomalies.csv"), index=False, encoding="utf-8")

    # 保存评估报告
    results["pipeline"] = {
        "include_rolling_features": include_rolling_features,
        "feature_count": X_preprocessed.shape[1],
        "feature_names": feature_names,
    }
    results["model_config"] = {
        "n_neighbors": n_neighbors,
        "n_estimators": n_estimators,
        "contamination": contamination,
        "novelty_detection": True,
    }
    results["detection_summary"] = {
        "total_records": len(output_df),
        "anomalies_detected": int(sum(hard_votes)),
        "anomaly_ratio": float(sum(hard_votes) / len(hard_votes)),
        "dynamic_threshold_95p": float(dynamic_threshold),
    }
    results["evaluation"] = eval_results
    results["threshold_analysis"] = {
        "percentile_95": float(dynamic_threshold),
        "severity_mean": float(np.mean(severity)),
        "severity_std": float(np.std(severity)),
    }

    with open(os.path.join(output_dir, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"✓ 结果已保存到: {output_dir}/")
    print(f"  - all_transactions.csv ({len(output_df)} 条记录)")
    print(f"  - anomalies.csv ({len(anomalies)} 条异常)")
    print(f"  - evaluation_report.json (完整评估报告)")

    print("\n" + "=" * 70)
    print("✓ 端到端 Pipeline 执行完成!")
    print("=" * 70)

    return output_df, results


def main():
    parser = argparse.ArgumentParser(description="端到端异常检测 Pipeline (基于 sklearn.pipeline)")
    parser.add_argument("--input", type=str, default="data/transactions.csv", help="输入 CSV 文件路径")
    parser.add_argument("--outdir", type=str, default="outputs_final", help="输出目录")
    parser.add_argument("--no-rolling", action="store_true", help="不包含滚动特征")
    parser.add_argument("--n-neighbors", type=int, default=35, help="LOF n_neighbors 参数")
    parser.add_argument("--n-estimators", type=int, default=300, help="IF n_estimators 参数")
    parser.add_argument("--contamination", type=float, default=0.02, help="异常比例预期")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")

    args = parser.parse_args()

    # 加载数据
    df = load_and_prepare_data(args.input)

    # 运行端到端 Pipeline
    run_end_to_end_detection(
        df=df,
        output_dir=args.outdir,
        include_rolling_features=not args.no_rolling,
        n_neighbors=args.n_neighbors,
        n_estimators=args.n_estimators,
        contamination=args.contamination,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()