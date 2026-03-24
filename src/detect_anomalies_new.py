import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from typing import Dict, Any

import sys
sys.path.insert(0, 'src')

from feature_pipeline import create_preprocessing_pipeline, get_feature_names
from anomaly_models import (
    AnomalyModelConfig,
    AnomalyEnsemble,
    ThresholdAnalyzer,
    VotingMechanism,
)
from evaluation import UnsupervisedEvaluator


def ensure_outdir(path: str):
    os.makedirs(path, exist_ok=True)


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def save_evaluation_report(report: Dict[str, Any], outdir: str):
    report_path = os.path.join(outdir, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=lambda x: float(x) if isinstance(x, np.generic) else x)


def run_anomaly_detection(
    df: pd.DataFrame,
    config: AnomalyModelConfig,
    include_rolling_features: bool = True,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    full_pipeline, feature_engineering_pipeline = create_preprocessing_pipeline(
        include_rolling_features=include_rolling_features
    )

    df_engineered = feature_engineering_pipeline.fit_transform(df)
    X = full_pipeline.fit_transform(df)

    feature_names = get_feature_names(include_rolling_features=include_rolling_features)

    ensemble = AnomalyEnsemble(config)
    ensemble.fit(X)

    labels, scores = ensemble.predict(X)

    zscore_flags = (df_engineered["zscore_7"].abs() >= 3.5) | (df_engineered["amount"] <= 0)
    zscore_flags = zscore_flags.astype(int).values

    combined_labels = labels.copy()
    combined_labels["zscore"] = zscore_flags

    combined_scores = scores.copy()
    combined_scores["zscore"] = zscore_flags.astype(float)

    hard_votes = VotingMechanism.hard_voting(combined_labels, threshold=2)
    severity = VotingMechanism.compute_severity(scores)

    threshold_analyzer = ThresholdAnalyzer(severity)
    dynamic_threshold = threshold_analyzer.get_threshold(method="percentile", percentile=98)

    evaluator = UnsupervisedEvaluator(X, labels=hard_votes, scores=severity)
    evaluation_report = evaluator.get_full_report(feature_names=feature_names)

    out = df_engineered.copy()
    out["iso_label"] = labels["isolation_forest"]
    out["lof_label"] = labels["local_outlier_factor"]
    out["ee_label"] = labels["elliptic_envelope"]
    out["zscore_label"] = zscore_flags
    out["votes"] = out[["iso_label", "lof_label", "ee_label", "zscore_label"]].sum(axis=1)
    out["iso_score"] = scores["isolation_forest"]
    out["lof_score"] = scores["local_outlier_factor"]
    out["ee_score"] = scores["elliptic_envelope"]
    out["severity"] = severity
    out["dynamic_threshold"] = dynamic_threshold
    out["anomaly_flag"] = hard_votes

    return out, evaluation_report


def generate_visualizations(df: pd.DataFrame, outdir: str):
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    df_plot = df.sample(n=min(20000, len(df)), random_state=42).sort_values("date")
    ax1.plot(df_plot["date"], df_plot["amount"], alpha=0.5, label="Normal")

    anomalies = df[df["anomaly_flag"] == 1].sort_values("date")
    if len(anomalies) > 0:
        ax1.scatter(
            anomalies["date"],
            anomalies["amount"],
            color="red",
            s=20,
            alpha=0.7,
            label="Anomaly",
        )
    ax1.set_title("Transaction Amount over Time with Anomalies (sample)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Amount")
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(os.path.join(outdir, "fig_amount_time.png"), dpi=160)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    normal = df[df["anomaly_flag"] == 0]["amount"]
    anomalies = df[df["anomaly_flag"] == 1]["amount"]
    ax2.hist(normal, bins=60, alpha=0.7, label="Normal", density=True)
    if len(anomalies) > 0:
        ax2.hist(anomalies, bins=30, alpha=0.7, color="red", label="Anomaly", density=True)
    ax2.set_title("Amount Distribution by Anomaly Status")
    ax2.set_xlabel("Amount")
    ax2.set_ylabel("Density")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(os.path.join(outdir, "fig_amount_hist.png"), dpi=160)
    plt.close(fig2)

    if "severity" in df.columns:
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        ax3.hist(df["severity"], bins=50, alpha=0.7)
        ax3.axvline(
            df["dynamic_threshold"].iloc[0],
            color="red",
            linestyle="--",
            label="Threshold",
        )
        ax3.set_title("Anomaly Severity Score Distribution")
        ax3.set_xlabel("Severity Score")
        ax3.set_ylabel("Count")
        ax3.legend()
        fig3.tight_layout()
        fig3.savefig(os.path.join(outdir, "fig_severity_dist.png"), dpi=160)
        plt.close(fig3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to transactions.csv")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--contamination", type=float, default=0.02)
    ap.add_argument("--n-neighbors", type=int, default=35)
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--vote-threshold", type=int, default=2)
    ap.add_argument("--novelty-detection", type=bool, default=True)
    ap.add_argument("--include-rolling-features", type=bool, default=True)
    args = ap.parse_args()

    ensure_outdir(args.outdir)

    df = load(args.input)

    config = AnomalyModelConfig(
        n_neighbors=args.n_neighbors,
        n_estimators=args.n_estimators,
        contamination=args.contamination,
        novelty_detection=args.novelty_detection,
    )

    result_df, evaluation_report = run_anomaly_detection(
        df, config, include_rolling_features=args.include_rolling_features
    )

    anomalies = result_df[result_df["anomaly_flag"] == 1].sort_values(
        ["severity"], ascending=False
    )
    anomalies.to_csv(os.path.join(args.outdir, "anomalies.csv"), index=False)

    result_df.to_csv(os.path.join(args.outdir, "all_transactions.csv"), index=False)

    save_evaluation_report(evaluation_report, args.outdir)

    generate_visualizations(result_df, args.outdir)

    print("[OK] Anomaly detection complete.")
    print(f"Total transactions processed: {len(result_df):,}")
    print(f"Flagged anomalies: {len(anomalies):,} ({len(anomalies)/len(result_df):.2%})")
    print(f"Dynamic severity threshold: {result_df['dynamic_threshold'].iloc[0]:.4f}")
    print(f"Outputs saved to: {args.outdir}")

    print("\n[Evaluation Metrics]")
    if "clustering_metrics" in evaluation_report:
        for metric, value in evaluation_report["clustering_metrics"].items():
            print(f"  {metric}: {value:.4f}")


if __name__ == "__main__":
    main()