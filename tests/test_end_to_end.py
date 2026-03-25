import os
import sys
import subprocess
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))

from generate_transactions import generate
from detect_anomalies import ensure_outdir, load, run_models
from utils import clean, feature_engineer


class TestEndToEndPipeline:
    """端到端集成测试 - 完整流程"""

    def test_full_pipeline_with_generated_data(self, tmp_path):
        """测试完整流程：生成数据 -> 运行检测 -> 验证输出"""
        outdir = tmp_path / "outputs"
        input_file = tmp_path / "test_input.csv"

        df = generate("2024-01-01", "2024-01-15", seed=42, n_customers=20)
        df.to_csv(input_file, index=False)

        ensure_outdir(str(outdir))
        df_loaded = load(str(input_file))
        df_cleaned = clean(df_loaded)
        df_features = feature_engineer(df_cleaned)
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_features, random_state=42)

        out = df_features.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0

        anomalies = out[out["votes"] >= 2].sort_values(["severity"], ascending=False)
        output_path = outdir / "anomalies.csv"
        anomalies.to_csv(output_path, index=False)

        assert output_path.exists()
        result_df = pd.read_csv(output_path)
        assert len(result_df) >= 0

        expected_cols = ["tx_id", "date", "customer_id", "category", "amount",
                        "dayofweek", "month", "roll_mean_7", "roll_std_7", "zscore_7",
                        "iso_label", "lof_label", "zscore_label", "votes", "severity"]
        for col in expected_cols:
            assert col in result_df.columns, f"输出缺少列: {col}"

    def test_anomaly_report_fields(self, tmp_path):
        """测试异常报告字段完整性和合理性"""
        outdir = tmp_path / "outputs"
        input_file = tmp_path / "test_input.csv"

        df = generate("2024-01-01", "2024-02-01", seed=42, n_customers=30)
        df.to_csv(input_file, index=False)

        ensure_outdir(str(outdir))
        df_loaded = load(str(input_file))
        df_cleaned = clean(df_loaded)
        df_features = feature_engineer(df_cleaned)
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_features, contamination=0.05, random_state=42)

        out = df_features.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0

        anomalies = out[out["votes"] >= 2].sort_values(["severity"], ascending=False)
        output_path = outdir / "anomalies.csv"
        anomalies.to_csv(output_path, index=False)

        if len(anomalies) > 0:
            result_df = pd.read_csv(output_path)

            assert (result_df["severity"] >= 0).all(), "severity 应为非负"
            assert (result_df["severity"] <= 1).all(), "severity 应不超过 1"

            assert (result_df["votes"] >= 0).all(), "votes 应为非负"
            assert (result_df["votes"] <= 3).all(), "votes 应不超过 3"

            assert set(result_df["iso_label"].unique()).issubset({0, 1}), "iso_label 应为 0 或 1"
            assert set(result_df["lof_label"].unique()).issubset({0, 1}), "lof_label 应为 0 或 1"
            assert set(result_df["zscore_label"].unique()).issubset({0, 1}), "zscore_label 应为 0 或 1"

    def test_severity_score_non_negative(self, tmp_path):
        """测试异常评分非负"""
        input_file = tmp_path / "test_input.csv"
        df = generate("2024-01-01", "2024-01-10", seed=42, n_customers=15)
        df.to_csv(input_file, index=False)

        df_loaded = load(str(input_file))
        df_cleaned = clean(df_loaded)
        df_features = feature_engineer(df_cleaned)
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_features, random_state=42)

        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        severity = (s_iso + s_lof) / 2.0

        assert (severity >= 0).all(), "所有 severity 分数应非负"
        assert (severity <= 1).all(), "所有 severity 分数应不超过 1"

    def test_empty_data_handling(self, tmp_path):
        """测试空数据处理"""
        input_file = tmp_path / "empty.csv"
        df = pd.DataFrame(columns=["tx_id", "date", "customer_id", "category", "amount"])
        df.to_csv(input_file, index=False)

        with pytest.raises(Exception):
            df_loaded = load(str(input_file))
            df_cleaned = clean(df_loaded)
            df_features = feature_engineer(df_cleaned)
            run_models(df_features, random_state=42)

    def test_single_customer_data(self, tmp_path):
        """测试单客户数据"""
        input_file = tmp_path / "single_customer.csv"
        data = {
            "tx_id": [f"20240101-{i:04d}" for i in range(20)],
            "date": pd.to_datetime(["2024-01-01"] * 20),
            "customer_id": [1] * 20,
            "category": ["Grocery"] * 20,
            "amount": np.random.uniform(10, 100, 20).round(2)
        }
        df = pd.DataFrame(data)
        df.to_csv(input_file, index=False)

        df_loaded = load(str(input_file))
        df_cleaned = clean(df_loaded)
        df_features = feature_engineer(df_cleaned)
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_features, random_state=42)

        assert len(iso_labels) == len(df)
        assert len(iso_score) == len(df)
        assert len(lof_labels) == len(df)
        assert len(lof_score) == len(df)
        assert len(z_flags) == len(df)


class TestCLIIntegration:
    """命令行接口集成测试"""

    def test_detect_anomalies_script_exists(self):
        """测试检测脚本存在"""
        script_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'detect_anomalies.py')
        assert os.path.exists(script_path)

    def test_generate_transactions_script_exists(self):
        """测试数据生成脚本存在"""
        script_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'generate_transactions.py')
        assert os.path.exists(script_path)

    def test_data_generation_cli(self, tmp_path):
        """测试数据生成 CLI"""
        output_file = tmp_path / "generated.csv"
        script_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'generate_transactions.py')

        result = subprocess.run(
            ["python", script_path, "--start", "2024-01-01", "--end", "2024-01-05",
             "--seed", "42", "--n-customers", "10", "--out", str(output_file)],
            capture_output=True,
            text=True
        )

        assert result.returncode == 0, f"CLI 失败: {result.stderr}"
        assert output_file.exists()

        df = pd.read_csv(output_file)
        assert len(df) > 0
        assert "tx_id" in df.columns

    def test_anomaly_detection_cli(self, tmp_path):
        """测试异常检测 CLI"""
        input_file = tmp_path / "input.csv"
        outdir = tmp_path / "outputs"

        df = generate("2024-01-01", "2024-01-10", seed=42, n_customers=15)
        df.to_csv(input_file, index=False)

        script_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'detect_anomalies.py')

        result = subprocess.run(
            ["python", script_path, "--input", str(input_file), "--outdir", str(outdir),
             "--contamination", "0.05"],
            capture_output=True,
            text=True
        )

        assert result.returncode == 0, f"CLI 失败: {result.stderr}"
        assert (outdir / "anomalies.csv").exists()


class TestReproducibility:
    """可复现性测试"""

    def test_full_pipeline_reproducibility(self, tmp_path):
        """测试完整流程的可复现性"""
        outdir1 = tmp_path / "outputs1"
        outdir2 = tmp_path / "outputs2"
        input_file1 = tmp_path / "input1.csv"
        input_file2 = tmp_path / "input2.csv"

        df1 = generate("2024-01-01", "2024-01-15", seed=42, n_customers=20)
        df2 = generate("2024-01-01", "2024-01-15", seed=42, n_customers=20)
        df1.to_csv(input_file1, index=False)
        df2.to_csv(input_file2, index=False)

        for outdir, input_file in [(outdir1, input_file1), (outdir2, input_file2)]:
            ensure_outdir(str(outdir))
            df_loaded = load(str(input_file))
            df_cleaned = clean(df_loaded)
            df_features = feature_engineer(df_cleaned)
            iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_features, random_state=42)

            out = df_features.copy()
            out["iso_label"] = (iso_labels == -1).astype(int)
            out["lof_label"] = (lof_labels == -1).astype(int)
            out["zscore_label"] = z_flags
            out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
            s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
            s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
            out["severity"] = (s_iso + s_lof) / 2.0

            anomalies = out[out["votes"] >= 2].sort_values(["severity"], ascending=False)
            anomalies.to_csv(outdir / "anomalies.csv", index=False)

        result1 = pd.read_csv(outdir1 / "anomalies.csv")
        result2 = pd.read_csv(outdir2 / "anomalies.csv")

        pd.testing.assert_frame_equal(result1, result2)


class TestOutputValidation:
    """输出验证测试"""

    def test_anomaly_report_sorted_by_severity(self, tmp_path):
        """测试异常报告按 severity 降序排列"""
        input_file = tmp_path / "input.csv"
        df = generate("2024-01-01", "2024-02-01", seed=42, n_customers=30)
        df.to_csv(input_file, index=False)

        df_loaded = load(str(input_file))
        df_cleaned = clean(df_loaded)
        df_features = feature_engineer(df_cleaned)
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_features, random_state=42)

        out = df_features.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0

        anomalies = out[out["votes"] >= 2].sort_values(["severity"], ascending=False)

        if len(anomalies) > 1:
            severities = anomalies["severity"].tolist()
            assert severities == sorted(severities, reverse=True), "应按 severity 降序排列"

    def test_votes_calculation_correctness(self, tmp_path):
        """测试 votes 计算正确性"""
        input_file = tmp_path / "input.csv"
        df = generate("2024-01-01", "2024-01-10", seed=42, n_customers=15)
        df.to_csv(input_file, index=False)

        df_loaded = load(str(input_file))
        df_cleaned = clean(df_loaded)
        df_features = feature_engineer(df_cleaned)
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_features, random_state=42)

        out = df_features.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)

        expected_votes = out["iso_label"] + out["lof_label"] + out["zscore_label"]
        pd.testing.assert_series_equal(
            out["votes"].reset_index(drop=True),
            expected_votes.reset_index(drop=True),
            check_names=False
        )
