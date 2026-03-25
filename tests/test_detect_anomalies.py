import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from detect_anomalies import ensure_outdir, load, run_models
from utils import clean, feature_engineer


class TestEnsureOutdirFunction:
    """测试 ensure_outdir 函数"""

    def test_creates_directory(self, temp_output_dir):
        """测试创建目录"""
        ensure_outdir(str(temp_output_dir))
        assert temp_output_dir.exists()

    def test_creates_nested_directory(self, tmp_path):
        """测试创建嵌套目录"""
        nested = tmp_path / "a" / "b" / "c"
        ensure_outdir(str(nested))
        assert nested.exists()

    def test_no_error_if_exists(self, temp_output_dir):
        """测试目录已存在时不报错"""
        temp_output_dir.mkdir()
        ensure_outdir(str(temp_output_dir))
        assert temp_output_dir.exists()


class TestLoadFunction:
    """测试 load 函数"""

    def test_loads_csv_with_date_parsing(self, temp_input_file):
        """测试加载 CSV 并解析日期"""
        df = pd.DataFrame({
            "tx_id": ["A", "B"],
            "date": ["2024-01-01", "2024-01-02"],
            "customer_id": [1, 2],
            "category": ["Grocery", "Home"],
            "amount": [100.0, 200.0]
        })
        df.to_csv(temp_input_file, index=False)

        result = load(str(temp_input_file))
        assert pd.api.types.is_datetime64_any_dtype(result["date"])
        assert len(result) == 2

    def test_preserves_all_columns(self, temp_input_file):
        """测试保留所有列"""
        df = pd.DataFrame({
            "tx_id": ["A"],
            "date": ["2024-01-01"],
            "customer_id": [1],
            "category": ["Grocery"],
            "amount": [100.0]
        })
        df.to_csv(temp_input_file, index=False)

        result = load(str(temp_input_file))
        assert list(result.columns) == ["tx_id", "date", "customer_id", "category", "amount"]


class TestRunModelsFunction:
    """测试 run_models 函数 - 核心异常检测逻辑"""

    def test_returns_expected_outputs(self, tiny_transactions_df):
        """测试返回预期的输出"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df)

        assert iso_labels is not None
        assert iso_score is not None
        assert lof_labels is not None
        assert lof_score is not None
        assert z_flags is not None

    def test_output_shapes_match_input(self, tiny_transactions_df):
        """测试输出形状与输入匹配"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)
        n_samples = len(df)

        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df)

        assert len(iso_labels) == n_samples
        assert len(iso_score) == n_samples
        assert len(lof_labels) == n_samples
        assert len(lof_score) == n_samples
        assert len(z_flags) == n_samples

    def test_isolation_forest_labels_values(self, tiny_transactions_df):
        """测试 Isolation Forest 标签值"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels, _, _, _, _ = run_models(df)

        assert set(np.unique(iso_labels)).issubset({-1, 1})

    def test_isolation_forest_scores_valid(self, tiny_transactions_df):
        """测试 Isolation Forest 分数有效（归一化后非负）"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        _, iso_score, _, _, _ = run_models(df)

        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        assert np.all(s_iso >= 0)
        assert np.all(s_iso <= 1)

    def test_lof_labels_values(self, tiny_transactions_df):
        """测试 LOF 标签值"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        _, _, lof_labels, _, _ = run_models(df)

        assert set(np.unique(lof_labels)).issubset({-1, 1})

    def test_lof_scores_non_negative(self, tiny_transactions_df):
        """测试 LOF 分数非负"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        _, _, _, lof_score, _ = run_models(df)

        assert np.all(lof_score >= 0)

    def test_zscore_flags_boolean(self, tiny_transactions_df):
        """测试 Z-score 标志是布尔类型"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        _, _, _, _, z_flags = run_models(df)

        assert z_flags.dtype == np.int64 or z_flags.dtype == bool

    def test_reproducibility_with_same_seed(self, tiny_transactions_df):
        """测试相同 seed 产生可复现结果"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels1, iso_score1, lof_labels1, lof_score1, z_flags1 = run_models(df, random_state=42)
        iso_labels2, iso_score2, lof_labels2, lof_score2, z_flags2 = run_models(df, random_state=42)

        np.testing.assert_array_equal(iso_labels1, iso_labels2)
        np.testing.assert_array_almost_equal(iso_score1, iso_score2)
        np.testing.assert_array_equal(z_flags1, z_flags2)

    def test_different_contamination_levels(self, tiny_transactions_df):
        """测试不同污染率参数"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels_low, _, _, _, _ = run_models(df, contamination=0.01, random_state=42)
        iso_labels_high, _, _, _, _ = run_models(df, contamination=0.1, random_state=42)

        n_anomalies_low = np.sum(iso_labels_low == -1)
        n_anomalies_high = np.sum(iso_labels_high == -1)

        assert n_anomalies_low <= n_anomalies_high

    def test_detects_extreme_values(self, sample_with_anomalies_df):
        """测试能够检测到极端值"""
        df = clean(sample_with_anomalies_df)
        df = feature_engineer(df)

        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df, contamination=0.2, random_state=42)

        extreme_idx = sample_with_anomalies_df["amount"].idxmax()
        assert iso_score[extreme_idx] > iso_score.min() or z_flags.iloc[extreme_idx] == 1


class TestAlgorithmBranches:
    """测试不同算法分支"""

    def test_isolation_forest_branch(self, tiny_transactions_df):
        """测试 Isolation Forest 分支"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels, iso_score, _, _, _ = run_models(df, random_state=42)

        assert iso_labels is not None
        assert len(iso_labels) == len(df)
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        assert np.all(s_iso >= 0)

    def test_lof_branch(self, tiny_transactions_df):
        """测试 LOF 分支"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        _, _, lof_labels, lof_score, _ = run_models(df)

        assert lof_labels is not None
        assert len(lof_labels) == len(df)
        assert np.all(lof_score >= 0)

    def test_zscore_branch(self, tiny_transactions_df):
        """测试 Z-score 分支"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        _, _, _, _, z_flags = run_models(df)

        assert z_flags is not None
        assert len(z_flags) == len(df)
        assert z_flags.dtype == np.int64 or z_flags.dtype == bool

    def test_all_branches_together(self, tiny_transactions_df):
        """测试所有分支一起运行"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df, random_state=42)

        assert len(iso_labels) == len(lof_labels) == len(z_flags) == len(df)


class TestOutputColumns:
    """测试输出列的完整性"""

    def test_expected_output_columns(self, tiny_transactions_df):
        """测试预期的输出列"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df, random_state=42)

        out = df.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0

        expected_cols = ["tx_id", "date", "customer_id", "category", "amount",
                        "dayofweek", "month", "roll_mean_7", "roll_std_7", "zscore_7",
                        "iso_label", "lof_label", "zscore_label", "votes", "severity"]

        for col in expected_cols:
            assert col in out.columns, f"缺少列: {col}"

    def test_votes_range(self, tiny_transactions_df):
        """测试 votes 列范围"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels, _, lof_labels, _, z_flags = run_models(df, random_state=42)

        out = df.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)

        assert out["votes"].min() >= 0
        assert out["votes"].max() <= 3

    def test_severity_range(self, tiny_transactions_df):
        """测试 severity 列范围"""
        df = clean(tiny_transactions_df)
        df = feature_engineer(df)

        iso_labels, iso_score, lof_labels, lof_score, _ = run_models(df, random_state=42)

        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        severity = (s_iso + s_lof) / 2.0

        assert severity.min() >= 0
        assert severity.max() <= 1
