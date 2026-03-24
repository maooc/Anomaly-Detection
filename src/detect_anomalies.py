import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional, List

from pipeline import (
    EndToEndAnomalyPipeline,
    ScoreAggregator,
    UnsupervisedEvaluator,
    ModelConfig,
    HyperparameterTuner,
    create_anomaly_pipeline,
)
from utils import zscore_flags


def ensure_outdir(path: str):
    os.makedirs(path, exist_ok=True)


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def run_hyperparameter_tuning(
    df: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
    rolling_windows: List[int],
    contamination_candidates: List[float],
    iso_n_estimators_candidates: List[int],
    lof_n_neighbors_candidates: List[int],
    random_state: int,
    evaluation_metric: str,
) -> Dict[str, Any]:
    tuner = HyperparameterTuner(
        contamination_candidates=contamination_candidates,
        iso_n_estimators_candidates=iso_n_estimators_candidates,
        lof_n_neighbors_candidates=lof_n_neighbors_candidates,
        random_state=random_state,
    )

    tuning_result = tuner.tune(
        df=df,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        rolling_windows=rolling_windows,
        evaluation_metric=evaluation_metric,
    )

    return tuning_result


def run_anomaly_detection(
    df: pd.DataFrame,
    config: ModelConfig,
) -> Dict[str, Any]:
    pipeline = create_anomaly_pipeline(config)
    result = pipeline.fit_predict(df)

    predictions = result["predictions"]
    df_prepared = result["prepared_df"]
    X_transformed = result["X_transformed"]

    z_flags = zscore_flags(df_prepared, th=3.5).astype(int).values

    severity, normalized_scores = ScoreAggregator.compute_severity(
        predictions["iso_score"],
        predictions["lof_score"],
        normalize_method=config.get("score_normalization", "robust"),
    )

    result_df = df_prepared.copy()
    result_df["iso_label"] = predictions["iso_label"]
    result_df["lof_label"] = predictions["lof_label"]
    result_df["zscore_label"] = z_flags
    result_df["iso_score"] = predictions["iso_score"]
    result_df["lof_score"] = predictions["lof_score"]
    result_df["iso_score_norm"] = normalized_scores["iso"]
    result_df["lof_score_norm"] = normalized_scores["lof"]
    result_df["severity"] = severity
    result_df["votes"] = result_df[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)

    iso_eval = UnsupervisedEvaluator.evaluate_model(
        X_transformed,
        predictions["iso_label"],
        predictions["iso_score"],
        expected_contamination=config.get("contamination"),
        model_name="isolation_forest",
    )
    lof_eval = UnsupervisedEvaluator.evaluate_model(
        X_transformed,
        predictions["lof_label"],
        predictions["lof_score"],
        expected_contamination=config.get("contamination"),
        model_name="local_outlier_factor",
    )

    ensemble_eval = UnsupervisedEvaluator.evaluate_ensemble(
        X_transformed,
        result_df["votes"].values,
        severity,
        vote_threshold=config.get("vote_threshold", 2),
        expected_contamination=config.get("contamination"),
    )

    evaluation = {
        "isolation_forest": iso_eval,
        "local_outlier_factor": lof_eval,
        "ensemble": ensemble_eval,
        "training_stats": pipeline.get_training_stats(),
    }

    return {
        "result_df": result_df,
        "evaluation": evaluation,
        "pipeline": pipeline,
        "X_transformed": X_transformed,
    }


def generate_report(
    result_df: pd.DataFrame,
    evaluation: Dict[str, Any],
    tuning_result: Optional[Dict[str, Any]],
    output_dir: str,
    config: ModelConfig,
) -> str:
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("ANOMALY DETECTION REPORT")
    report_lines.append("=" * 70)

    stats = evaluation.get("training_stats", {})
    report_lines.append(f"\n[Data Statistics]")
    report_lines.append(f"  Total samples processed: {stats.get('n_samples', 'N/A')}")
    report_lines.append(f"  Feature dimensions: {stats.get('n_features', 'N/A')}")
    feature_names = stats.get('feature_names', [])
    if feature_names:
        report_lines.append(f"  Features used ({len(feature_names)}): {', '.join(feature_names[:10])}{'...' if len(feature_names) > 10 else ''}")
    cleaner_stats = stats.get("cleaner_stats", {})
    report_lines.append(f"  Removed duplicates: {cleaner_stats.get('removed_duplicates', 0)}")
    report_lines.append(f"  Removed invalid amounts: {cleaner_stats.get('removed_invalid_amounts', 0)}")

    if tuning_result:
        report_lines.append(f"\n[Hyperparameter Tuning Results]")
        report_lines.append(f"  Evaluation metric: {tuning_result.get('evaluation_metric', 'N/A')}")
        best_params = tuning_result.get("best_params", {})
        report_lines.append(f"  Best parameters:")
        report_lines.append(f"    contamination: {best_params.get('contamination', 'N/A')}")
        report_lines.append(f"    iso_n_estimators: {best_params.get('iso_n_estimators', 'N/A')}")
        report_lines.append(f"    lof_n_neighbors: {best_params.get('lof_n_neighbors', 'N/A')}")
        report_lines.append(f"  Best score: {tuning_result.get('best_score', 0):.4f}")
        report_lines.append(f"  Total configurations tested: {len(tuning_result.get('all_results', []))}")

    report_lines.append(f"\n[Configuration Used]")
    report_lines.append(f"  Contamination: {config.get('contamination')}")
    report_lines.append(f"  ISO n_estimators: {config.get('iso_n_estimators')}")
    report_lines.append(f"  LOF n_neighbors: {config.get('lof_n_neighbors')}")
    report_lines.append(f"  Score normalization: {config.get('score_normalization')}")
    report_lines.append(f"  Vote threshold: {config.get('vote_threshold')}")

    report_lines.append(f"\n[Isolation Forest Evaluation]")
    iso_eval = evaluation.get("isolation_forest", {})
    report_lines.append(f"  Silhouette Score: {iso_eval.get('silhouette_score', 0):.4f}")
    report_lines.append(f"  Anomalies detected: {iso_eval.get('n_anomalies', 0)}")
    report_lines.append(f"  Normal samples: {iso_eval.get('n_normal', 0)}")
    report_lines.append(f"  Anomaly rate: {iso_eval.get('anomaly_rate', 0):.4f}")
    dist_stats = iso_eval.get("distribution_stats", {})
    report_lines.append(f"  Separation ratio: {dist_stats.get('separation_ratio', 0):.4f}")
    report_lines.append(f"  Anomaly score mean: {dist_stats.get('anomaly_mean', 0):.4f}")
    report_lines.append(f"  Normal score mean: {dist_stats.get('normal_mean', 0):.4f}")

    report_lines.append(f"\n[Local Outlier Factor Evaluation]")
    lof_eval = evaluation.get("local_outlier_factor", {})
    report_lines.append(f"  Silhouette Score: {lof_eval.get('silhouette_score', 0):.4f}")
    report_lines.append(f"  Anomalies detected: {lof_eval.get('n_anomalies', 0)}")
    report_lines.append(f"  Normal samples: {lof_eval.get('n_normal', 0)}")
    report_lines.append(f"  Anomaly rate: {lof_eval.get('anomaly_rate', 0):.4f}")
    dist_stats = lof_eval.get("distribution_stats", {})
    report_lines.append(f"  Separation ratio: {dist_stats.get('separation_ratio', 0):.4f}")
    report_lines.append(f"  Anomaly score mean: {dist_stats.get('anomaly_mean', 0):.4f}")
    report_lines.append(f"  Normal score mean: {dist_stats.get('normal_mean', 0):.4f}")

    ensemble_eval = evaluation.get("ensemble", {})
    vote_threshold = ensemble_eval.get("vote_threshold", 2)
    anomalies = result_df[result_df["votes"] >= vote_threshold]
    report_lines.append(f"\n[Ensemble Results]")
    report_lines.append(f"  Vote threshold: {vote_threshold}")
    report_lines.append(f"  Silhouette Score: {ensemble_eval.get('silhouette_score', 0):.4f}")
    report_lines.append(f"  Final anomalies: {len(anomalies)}")
    report_lines.append(f"  Anomaly rate: {ensemble_eval.get('anomaly_rate', 0):.4f}")
    severity_stats = ensemble_eval.get("severity_stats", {})
    report_lines.append(f"  Severity stats:")
    report_lines.append(f"    Min: {severity_stats.get('min', 0):.4f}")
    report_lines.append(f"    Max: {severity_stats.get('max', 0):.4f}")
    report_lines.append(f"    Mean: {severity_stats.get('mean', 0):.4f}")
    report_lines.append(f"    Std: {severity_stats.get('std', 0):.4f}")
    report_lines.append(f"    Median: {severity_stats.get('median', 0):.4f}")

    vote_dist = result_df["votes"].value_counts().sort_index()
    report_lines.append(f"  Vote distribution:")
    for v, count in vote_dist.items():
        label = "anomaly" if v >= vote_threshold else "normal"
        report_lines.append(f"    {v} votes: {count:,} ({label})")

    report_lines.append("\n" + "=" * 70)

    report_text = "\n".join(report_lines)

    report_path = os.path.join(output_dir, "evaluation_report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    eval_json = {
        "configuration": config.to_dict(),
        "hyperparameter_tuning": {
            "performed": tuning_result is not None,
            "best_params": tuning_result.get("best_params") if tuning_result else None,
            "best_score": tuning_result.get("best_score") if tuning_result else None,
            "n_configurations_tested": len(tuning_result.get("all_results", [])) if tuning_result else 0,
        },
        "isolation_forest": iso_eval,
        "local_outlier_factor": lof_eval,
        "ensemble": ensemble_eval,
        "training_stats": {
            "n_samples": stats.get("n_samples"),
            "n_features": stats.get("n_features"),
            "feature_names": feature_names,
            "cleaner_stats": cleaner_stats,
        },
    }

    eval_json_path = os.path.join(output_dir, "evaluation_metrics.json")
    with open(eval_json_path, "w") as f:
        json.dump(eval_json, f, indent=2, default=str)

    if tuning_result:
        tuning_json_path = os.path.join(output_dir, "hyperparameter_tuning_results.json")
        tuning_summary = {
            "best_params": tuning_result.get("best_params"),
            "best_score": tuning_result.get("best_score"),
            "evaluation_metric": tuning_result.get("evaluation_metric"),
            "all_results": [
                {
                    "params": r["params"],
                    "score": r["score"],
                    "iso_silhouette": r["iso_eval"]["silhouette_score"],
                    "lof_silhouette": r["lof_eval"]["silhouette_score"],
                    "iso_separation": r["iso_eval"]["distribution_stats"]["separation_ratio"],
                    "lof_separation": r["lof_eval"]["distribution_stats"]["separation_ratio"],
                }
                for r in tuning_result.get("all_results", [])
            ],
        }
        with open(tuning_json_path, "w") as f:
            json.dump(tuning_summary, f, indent=2)

    return report_text


def create_visualizations(
    result_df: pd.DataFrame,
    output_dir: str,
    vote_threshold: int = 2,
):
    fig1, ax1 = plt.subplots(figsize=(14, 5))
    df_plot = result_df.sample(n=min(20000, len(result_df)), random_state=42).sort_values("date")
    ax1.plot(df_plot["date"], df_plot["amount"], alpha=0.4, linewidth=0.8, label="Normal")
    anomalies_plot = df_plot[df_plot["votes"] >= vote_threshold]
    ax1.scatter(
        anomalies_plot["date"],
        anomalies_plot["amount"],
        c="red",
        s=25,
        alpha=0.7,
        label=f"Anomalies (votes>={vote_threshold})",
    )
    ax1.set_title("Transaction Amount over Time (with Anomalies)")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Amount")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(os.path.join(output_dir, "fig_amount_time.png"), dpi=160)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.hist(result_df["amount"], bins=60, alpha=0.7, label="All transactions", color="steelblue")
    anomalies = result_df[result_df["votes"] >= vote_threshold]
    ax2.hist(anomalies["amount"], bins=60, alpha=0.7, color="red", label="Anomalies")
    ax2.set_title("Amount Distribution")
    ax2.set_xlabel("Amount")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, "fig_amount_hist.png"), dpi=160)
    plt.close(fig2)

    fig3, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(result_df["iso_score_norm"], bins=50, alpha=0.7, color="steelblue", label="ISO Score")
    ax.axvline(x=0.5, color="r", linestyle="--", linewidth=2, label="Threshold")
    ax.set_title("Isolation Forest Score Distribution (Normalized)")
    ax.set_xlabel("Normalized Score")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.hist(result_df["lof_score_norm"], bins=50, alpha=0.7, color="darkorange", label="LOF Score")
    ax.axvline(x=0.5, color="r", linestyle="--", linewidth=2, label="Threshold")
    ax.set_title("Local Outlier Factor Score Distribution (Normalized)")
    ax.set_xlabel("Normalized Score")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig3.tight_layout()
    fig3.savefig(os.path.join(output_dir, "fig_score_distributions.png"), dpi=160)
    plt.close(fig3)

    fig4, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    vote_counts = result_df["votes"].value_counts().sort_index()
    colors = ["green" if v < vote_threshold else "red" for v in vote_counts.index]
    ax.bar(vote_counts.index, vote_counts.values, color=colors, alpha=0.7)
    ax.set_title("Vote Distribution")
    ax.set_xlabel("Number of Votes")
    ax.set_ylabel("Count")
    ax.set_xticks([0, 1, 2, 3])
    ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1]
    ax.hist(result_df["severity"], bins=50, alpha=0.7, color="purple", label="Severity")
    ax.axvline(x=result_df["severity"].median(), color="r", linestyle="--", linewidth=2, label="Median")
    ax.set_title("Severity Score Distribution")
    ax.set_xlabel("Severity Score")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig4.tight_layout()
    fig4.savefig(os.path.join(output_dir, "fig_vote_severity_distribution.png"), dpi=160)
    plt.close(fig4)

    fig5, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        result_df["iso_score_norm"],
        result_df["lof_score_norm"],
        c=result_df["votes"],
        cmap="RdYlGn_r",
        alpha=0.5,
        s=10,
    )
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Isolation Forest Score (normalized)")
    ax.set_ylabel("Local Outlier Factor Score (normalized)")
    ax.set_title("Model Score Correlation")
    ax.grid(True, alpha=0.3)
    fig5.tight_layout()
    fig5.savefig(os.path.join(output_dir, "fig_score_correlation.png"), dpi=160)
    plt.close(fig5)


def main():
    ap = argparse.ArgumentParser(description="Anomaly Detection Pipeline with Hyperparameter Tuning")
    ap.add_argument("--input", required=True, help="path to transactions.csv")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--contamination", type=float, default=0.02)
    ap.add_argument("--iso-n-estimators", type=int, default=300)
    ap.add_argument("--lof-n-neighbors", type=int, default=35)
    ap.add_argument("--random-state", type=int, default=42)
    ap.add_argument("--vote-threshold", type=int, default=2)
    ap.add_argument("--score-normalization", default="robust",
                    choices=["minmax", "robust", "zscore", "rank"])
    ap.add_argument("--tune", action="store_true",
                    help="Run hyperparameter tuning before detection")
    ap.add_argument("--tune-contamination", type=float, nargs="+",
                    default=[0.01, 0.02, 0.03, 0.05],
                    help="Contamination values to try during tuning")
    ap.add_argument("--tune-iso-n-estimators", type=int, nargs="+",
                    default=[100, 200, 300],
                    help="n_estimators values for IsolationForest")
    ap.add_argument("--tune-lof-n-neighbors", type=int, nargs="+",
                    default=[20, 35, 50],
                    help="n_neighbors values for LOF")
    ap.add_argument("--tune-metric", default="silhouette",
                    choices=["silhouette", "separation"],
                    help="Metric for hyperparameter selection")
    args = ap.parse_args()

    ensure_outdir(args.outdir)

    df = load(args.input)

    tuning_result = None
    if args.tune:
        print("[INFO] Running hyperparameter tuning...")
        numeric_features = [
            "amount", "zscore_7", "roll_mean_7", "roll_std_7",
            "dayofweek", "month", "dayofmonth", "is_weekend", "weekofyear"
        ]
        categorical_features = ["category"]

        tuning_result = run_hyperparameter_tuning(
            df=df,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            rolling_windows=[7],
            contamination_candidates=args.tune_contamination,
            iso_n_estimators_candidates=args.tune_iso_n_estimators,
            lof_n_neighbors_candidates=args.tune_lof_n_neighbors,
            random_state=args.random_state,
            evaluation_metric=args.tune_metric,
        )

        print(f"[INFO] Best parameters found: {tuning_result['best_params']}")
        print(f"[INFO] Best score: {tuning_result['best_score']:.4f}")

        best_params = tuning_result["best_params"]
        config = ModelConfig(
            contamination=best_params["contamination"],
            random_state=args.random_state,
            iso_n_estimators=best_params["iso_n_estimators"],
            lof_n_neighbors=best_params["lof_n_neighbors"],
            score_normalization=args.score_normalization,
            vote_threshold=args.vote_threshold,
        )
    else:
        config = ModelConfig(
            contamination=args.contamination,
            random_state=args.random_state,
            iso_n_estimators=args.iso_n_estimators,
            lof_n_neighbors=args.lof_n_neighbors,
            score_normalization=args.score_normalization,
            vote_threshold=args.vote_threshold,
        )

    print("[INFO] Running anomaly detection...")
    results = run_anomaly_detection(df, config)

    result_df = results["result_df"]
    evaluation = results["evaluation"]

    anomalies = result_df[result_df["votes"] >= args.vote_threshold].sort_values(
        ["severity"], ascending=False
    )
    anomalies.to_csv(os.path.join(args.outdir, "anomalies.csv"), index=False)

    result_df.to_csv(os.path.join(args.outdir, "full_results.csv"), index=False)

    report = generate_report(result_df, evaluation, tuning_result, args.outdir, config)
    print(report)

    create_visualizations(result_df, args.outdir, args.vote_threshold)

    print(f"\n[OK] Anomaly detection complete.")
    print(f"Flagged anomalies: {len(anomalies):,}")
    print(f"Outputs saved to: {args.outdir}")


if __name__ == "__main__":
    main()
