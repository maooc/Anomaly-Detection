"""
异常检测主脚本 - 使用统一端到端 Pipeline

该脚本使用 UnifiedAnomalyDetectionPipeline 进行完整的异常检测流程，
确保训练与推理阶段的数据变换完全一致。
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any

from unified_pipeline import UnifiedAnomalyDetectionPipeline, AnomalyDetectionConfig


def ensure_outdir(path: str):
    """确保输出目录存在"""
    os.makedirs(path, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    """加载数据"""
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def save_evaluation_report(evaluation: Dict[str, Any], outdir: str):
    """保存评估报告为 JSON"""
    report_path = os.path.join(outdir, "evaluation_report.json")
    
    def convert_to_native(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        return obj
    
    report = convert_to_native(evaluation)
    
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"[INFO] 评估报告已保存至: {report_path}")


def generate_visualizations(df: pd.DataFrame, predictions: Dict[str, Any], outdir: str):
    """生成可视化图表"""
    out = df.copy()
    out["iso_label"] = (predictions['iso_label'] == -1).astype(int)
    out["lof_label"] = (predictions['lof_label'] == -1).astype(int)
    out["zscore_label"] = (predictions['zscore_label'] == -1).astype(int)
    out["votes"] = predictions['votes']
    out["severity"] = predictions['severity']
    out["iso_score"] = predictions['iso_score']
    out["lof_score"] = predictions['lof_score']
    out["zscore_score"] = predictions['zscore_score']
    out["is_anomaly"] = predictions['is_anomaly']
    
    # 1. 时间序列图
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    df_plot = out.sample(n=min(20000, len(out)), random_state=42).sort_values("date")
    
    normal_mask = df_plot["is_anomaly"] == False
    anomaly_mask = df_plot["is_anomaly"] == True
    
    ax1.scatter(df_plot.loc[normal_mask, "date"],
                df_plot.loc[normal_mask, "amount"],
                c='blue', alpha=0.3, s=10, label='Normal')
    
    if anomaly_mask.any():
        ax1.scatter(df_plot.loc[anomaly_mask, "date"],
                    df_plot.loc[anomaly_mask, "amount"],
                    c='red', alpha=0.8, s=30, label='Anomaly')
    
    ax1.set_title("Transaction Amount over Time (sample)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Amount")
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(os.path.join(outdir, "fig_amount_time.png"), dpi=160)
    plt.close(fig1)
    
    # 2. 金额分布图
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.hist(out["amount"], bins=60, alpha=0.7, color='blue', edgecolor='black')
    ax2.set_title("Amount Distribution")
    ax2.set_xlabel("Amount")
    ax2.set_ylabel("Count")
    fig2.tight_layout()
    fig2.savefig(os.path.join(outdir, "fig_amount_hist.png"), dpi=160)
    plt.close(fig2)
    
    # 3. 异常分数分布图
    fig3, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].hist(out["iso_score"], bins=50, alpha=0.7, color='green')
    axes[0].set_title("Isolation Forest Scores")
    axes[0].set_xlabel("Score")
    axes[0].set_ylabel("Count")
    
    axes[1].hist(out["lof_score"], bins=50, alpha=0.7, color='orange')
    axes[1].set_title("LOF Scores")
    axes[1].set_xlabel("Score")
    
    axes[2].hist(out["severity"], bins=50, alpha=0.7, color='red')
    axes[2].set_title("Aggregated Severity")
    axes[2].set_xlabel("Severity")
    
    fig3.tight_layout()
    fig3.savefig(os.path.join(outdir, "fig_score_distributions.png"), dpi=160)
    plt.close(fig3)
    
    # 4. 投票分布图
    fig4, ax4 = plt.subplots(figsize=(8, 4))
    vote_counts = out["votes"].value_counts().sort_index()
    colors = ['green', 'yellow', 'orange', 'red']
    ax4.bar(vote_counts.index, vote_counts.values, color=colors[:len(vote_counts)])
    ax4.set_title("Anomaly Vote Distribution")
    ax4.set_xlabel("Number of Votes")
    ax4.set_ylabel("Count")
    fig4.tight_layout()
    fig4.savefig(os.path.join(outdir, "fig_vote_distribution.png"), dpi=160)
    plt.close(fig4)
    
    return out


def main():
    ap = argparse.ArgumentParser(description="统一端到端异常检测系统")
    ap.add_argument("--input", required=True, help="输入数据文件路径 (transactions.csv)")
    ap.add_argument("--outdir", default="outputs", help="输出目录")
    ap.add_argument("--contamination", type=float, default=0.02, help="预期异常比例")
    ap.add_argument("--random-state", type=int, default=42, help="随机种子")
    ap.add_argument("--iso-n-estimators", type=int, default=300, help="Isolation Forest 树数量")
    ap.add_argument("--lof-n-neighbors", type=int, default=35, help="LOF 邻居数量")
    ap.add_argument("--zscore-threshold", type=float, default=3.5, help="Z-score 阈值")
    ap.add_argument("--votes-threshold", type=int, default=2, help="投票阈值")
    ap.add_argument("--auto-tune", action="store_true", help="启用超参自动调优")
    ap.add_argument("--save-model", default=None, help="保存模型路径")
    ap.add_argument("--load-model", default=None, help="加载预训练模型路径")
    args = ap.parse_args()
    
    ensure_outdir(args.outdir)
    
    print("[INFO] 正在加载数据...")
    df = load_data(args.input)
    print(f"[INFO] 加载了 {len(df):,} 条记录")
    
    # 创建或加载 Pipeline
    if args.load_model and os.path.exists(args.load_model):
        print(f"[INFO] 正在加载预训练模型: {args.load_model}")
        pipeline = UnifiedAnomalyDetectionPipeline.load(args.load_model)
        predictions = pipeline.predict(df)
    else:
        # 创建配置
        config = AnomalyDetectionConfig(
            contamination=args.contamination,
            random_state=args.random_state,
            iso_n_estimators=args.iso_n_estimators,
            lof_n_neighbors=args.lof_n_neighbors,
            zscore_threshold=args.zscore_threshold
        )
        
        # 创建并训练 Pipeline
        pipeline = UnifiedAnomalyDetectionPipeline(
            config=config,
            auto_tune=args.auto_tune
        )
        
        print("[INFO] 开始训练统一端到端 Pipeline...")
        pipeline.fit(df)
        
        # 预测
        predictions = pipeline.predict(df)
        
        # 保存模型
        if args.save_model:
            pipeline.save(args.save_model)
    
    # 生成输出 DataFrame
    out = df.copy()
    out["iso_label"] = (predictions['iso_label'] == -1).astype(int)
    out["lof_label"] = (predictions['lof_label'] == -1).astype(int)
    out["zscore_label"] = (predictions['zscore_label'] == -1).astype(int)
    out["votes"] = predictions['votes']
    out["severity"] = predictions['severity']
    out["iso_score"] = predictions['iso_score']
    out["lof_score"] = predictions['lof_score']
    out["zscore_score"] = predictions['zscore_score']
    
    # 筛选异常
    anomalies = out[out["votes"] >= args.votes_threshold].sort_values(["severity"], ascending=False)
    
    # 保存结果
    anomalies.to_csv(os.path.join(args.outdir, "anomalies.csv"), index=False)
    out.to_csv(os.path.join(args.outdir, "all_transactions_with_scores.csv"), index=False)
    
    # 保存评估报告
    evaluation = pipeline.get_evaluation_report()
    save_evaluation_report(evaluation, args.outdir)
    
    # 生成可视化
    print("[INFO] 正在生成可视化图表...")
    generate_visualizations(df, predictions, args.outdir)
    
    # 打印最终摘要
    print(f"\n[OK] 异常检测完成!")
    print(f"  - 总记录数: {len(df):,}")
    print(f"  - 标记的异常数: {len(anomalies):,} ({len(anomalies)/len(df)*100:.2f}%)")
    print(f"  - 输出目录: {args.outdir}")


if __name__ == "__main__":
    main()
