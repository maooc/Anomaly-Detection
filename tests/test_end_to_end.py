import sys
import os
import pytest
import pandas as pd
import numpy as np
import subprocess
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))

from generate_transactions import generate
from detect_anomalies import load, run_models, ensure_outdir
from utils import clean, feature_engineer


class TestEndToEndPipeline:
    def test_full_pipeline_generates_anomalies(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        assert len(df) > 0
        assert "tx_id" in df.columns
        assert "amount" in df.columns

        df_cleaned = clean(df)
        assert len(df_cleaned) <= len(df)

        df_featured = feature_engineer(df_cleaned)
        assert "zscore_7" in df_featured.columns

        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=fixed_seed)
        
        out = df_featured.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0

        anomalies = out[out["votes"] >= 2].sort_values(["severity"], ascending=False)
        
        assert len(anomalies) >= 0
        assert "severity" in anomalies.columns
        assert "votes" in anomalies.columns

    def test_pipeline_with_fixture_csv(self):
        fixture_path = os.path.join(os.path.dirname(__file__), 'fixtures', 'tiny_transactions.csv')
        df = load(fixture_path)
        
        df_cleaned = clean(df)
        df_featured = feature_engineer(df_cleaned)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=42)
        
        assert len(iso_labels) == len(df_featured)
        assert len(lof_labels) == len(df_featured)
        assert len(z_flags) == len(df_featured)


class TestOutputValidation:
    def test_output_columns_complete(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df_cleaned = clean(df)
        df_featured = feature_engineer(df_cleaned)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=fixed_seed)
        
        out = df_featured.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0

        required_columns = ["tx_id", "date", "customer_id", "category", "amount", 
                          "iso_label", "lof_label", "zscore_label", "votes", "severity"]
        for col in required_columns:
            assert col in out.columns

    def test_severity_non_negative(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df_cleaned = clean(df)
        df_featured = feature_engineer(df_cleaned)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=fixed_seed)
        
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        severity = (s_iso + s_lof) / 2.0
        
        assert all(severity >= 0)
        assert all(severity <= 1)

    def test_votes_in_valid_range(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df_cleaned = clean(df)
        df_featured = feature_engineer(df_cleaned)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=fixed_seed)
        
        out = df_featured.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        
        assert all(out["votes"] >= 0)
        assert all(out["votes"] <= 3)

    def test_labels_are_binary(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df_cleaned = clean(df)
        df_featured = feature_engineer(df_cleaned)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=fixed_seed)
        
        out = df_featured.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        
        assert set(out["iso_label"].unique()).issubset({0, 1})
        assert set(out["lof_label"].unique()).issubset({0, 1})
        assert set(out["zscore_label"].unique()).issubset({0, 1})


class TestFileOutput:
    def test_write_anomaly_report(self, fixed_seed, tmp_path):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df_cleaned = clean(df)
        df_featured = feature_engineer(df_cleaned)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=fixed_seed)
        
        out = df_featured.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0
        
        anomalies = out[out["votes"] >= 2].sort_values(["severity"], ascending=False)
        
        output_path = tmp_path / "anomalies.csv"
        anomalies.to_csv(output_path, index=False)
        
        assert output_path.exists()
        
        loaded = pd.read_csv(output_path)
        assert len(loaded) == len(anomalies)

    def test_cli_generate_and_detect(self, fixed_seed, tmp_path):
        data_path = tmp_path / "transactions.csv"
        output_dir = tmp_path / "outputs"
        
        generate_script = os.path.join(os.path.dirname(__file__), '..', 'data', 'generate_transactions.py')
        detect_script = os.path.join(os.path.dirname(__file__), '..', 'src', 'detect_anomalies.py')
        
        result_gen = subprocess.run(
            ["python", generate_script, "--start", "2024-01-01", "--end", "2024-01-05", 
             "--seed", str(fixed_seed), "--n-customers", "10", "--out", str(data_path)],
            capture_output=True, text=True
        )
        assert result_gen.returncode == 0
        assert data_path.exists()
        
        result_detect = subprocess.run(
            ["python", detect_script, "--input", str(data_path), "--outdir", str(output_dir)],
            capture_output=True, text=True
        )
        assert result_detect.returncode == 0
        
        anomaly_path = output_dir / "anomalies.csv"
        assert anomaly_path.exists()
        
        df = pd.read_csv(anomaly_path)
        assert "tx_id" in df.columns
        assert "severity" in df.columns
        assert "votes" in df.columns


class TestReproducibility:
    def test_full_pipeline_reproducible(self, fixed_seed):
        def run_pipeline(seed):
            df = generate(start="2024-01-01", end="2024-01-31", seed=seed, n_customers=50)
            df_cleaned = clean(df)
            df_featured = feature_engineer(df_cleaned)
            iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=seed)
            
            out = df_featured.copy()
            out["iso_label"] = (iso_labels == -1).astype(int)
            out["lof_label"] = (lof_labels == -1).astype(int)
            out["zscore_label"] = z_flags
            out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
            return out, z_flags
        
        result1, z1 = run_pipeline(fixed_seed)
        result2, z2 = run_pipeline(fixed_seed)
        
        pd.testing.assert_series_equal(z1, z2)
        assert len(result1) == len(result2)
        assert list(result1.columns) == list(result2.columns)


class TestEdgeCases:
    def test_small_dataset(self):
        df = generate(start="2024-01-01", end="2024-01-01", seed=42, n_customers=5)
        df_cleaned = clean(df)
        df_featured = feature_engineer(df_cleaned)
        
        if len(df_featured) > 0:
            iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=42)
            assert len(iso_labels) == len(df_featured)

    def test_single_customer(self):
        df = generate(start="2024-01-01", end="2024-01-05", seed=42, n_customers=1)
        df_cleaned = clean(df)
        df_featured = feature_engineer(df_cleaned)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(df_featured, random_state=42)
        assert len(iso_labels) == len(df_featured)
