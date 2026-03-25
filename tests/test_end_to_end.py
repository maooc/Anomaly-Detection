"""End-to-end integration tests for the anomaly detection pipeline"""
import os
import sys
import pytest
import pandas as pd
import numpy as np
import subprocess
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))

from generate_transactions import generate
from detect_anomalies import main as detect_main, load, ensure_outdir
from utils import clean, feature_engineer


class TestEndToEndPipeline:
    """End-to-end tests for the complete anomaly detection pipeline"""
    
    def test_generate_small_sample(self):
        """Test generating a small sample dataset"""
        df = generate(
            start='2023-01-01',
            end='2023-01-10',
            seed=42,
            n_customers=20
        )
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert list(df.columns) == ['tx_id', 'date', 'customer_id', 'category', 'amount']
        
        assert not df['tx_id'].duplicated().any()
        assert pd.api.types.is_datetime64_any_dtype(df['date'])
    
    def test_full_pipeline_python_api(self, temp_output_dir):
        """Test the full pipeline using Python API"""
        df = generate(
            start='2023-01-01',
            end='2023-01-15',
            seed=42,
            n_customers=20
        )
        
        input_file = os.path.join(str(temp_output_dir), 'test_transactions.csv')
        df.to_csv(input_file, index=False)
        
        loaded_df = load(input_file)
        cleaned_df = clean(loaded_df)
        engineered_df = feature_engineer(cleaned_df)
        
        from detect_anomalies import run_models
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(
            engineered_df, contamination=0.02, random_state=42
        )
        
        out = engineered_df.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags.astype(int) if isinstance(z_flags, np.ndarray) else z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0
        
        output_file = os.path.join(str(temp_output_dir), 'anomalies.csv')
        anomalies = out[out["votes"] >= 2].sort_values(["severity"], ascending=False)
        anomalies.to_csv(output_file, index=False)
        
        assert os.path.exists(output_file)
        result_df = pd.read_csv(output_file)
        
        assert isinstance(result_df, pd.DataFrame)
        
        if len(result_df) > 0:
            expected_columns = ['tx_id', 'date', 'customer_id', 'category', 'amount',
                              'dayofweek', 'month', 'roll_mean_7', 'roll_std_7', 'zscore_7',
                              'iso_label', 'lof_label', 'zscore_label', 'votes', 'severity']
            
            for col in expected_columns:
                assert col in result_df.columns, f"Missing column: {col}"
            
            assert all(result_df['severity'] >= 0)
            assert all(result_df['severity'] <= 1)
            assert all(result_df['votes'] >= 2)
            assert all(result_df['votes'] <= 3)
    
    def test_pipeline_via_command_line(self, temp_output_dir):
        """Test the full pipeline via command line"""
        project_root = os.path.join(os.path.dirname(__file__), '..')
        data_dir = os.path.join(project_root, 'data')
        src_dir = os.path.join(project_root, 'src')
        
        input_file = os.path.join(str(temp_output_dir), 'test_transactions.csv')
        gen_cmd = [
            sys.executable,
            os.path.join(data_dir, 'generate_transactions.py'),
            '--start', '2023-01-01',
            '--end', '2023-01-10',
            '--seed', '42',
            '--n-customers', '20',
            '--out', input_file
        ]
        
        result = subprocess.run(gen_cmd, capture_output=True, text=True, cwd=project_root)
        assert result.returncode == 0, f"Data generation failed: {result.stderr}"
        assert os.path.exists(input_file)
        
        out_dir = os.path.join(str(temp_output_dir), 'outputs')
        detect_cmd = [
            sys.executable,
            os.path.join(src_dir, 'detect_anomalies.py'),
            '--input', input_file,
            '--outdir', out_dir,
            '--contamination', '0.05'
        ]
        
        result = subprocess.run(detect_cmd, capture_output=True, text=True, cwd=project_root)
        assert result.returncode == 0, f"Anomaly detection failed: {result.stderr}"
        
        output_csv = os.path.join(out_dir, 'anomalies.csv')
        fig1 = os.path.join(out_dir, 'fig_amount_time.png')
        fig2 = os.path.join(out_dir, 'fig_amount_hist.png')
        
        assert os.path.exists(output_csv), "Anomaly report CSV not found"
        assert os.path.exists(fig1), "Time series plot not found"
        assert os.path.exists(fig2), "Histogram plot not found"
        
        anomaly_df = pd.read_csv(output_csv, parse_dates=['date'])
        
        assert pd.api.types.is_datetime64_any_dtype(anomaly_df['date'])
        assert pd.api.types.is_integer_dtype(anomaly_df['customer_id'])
        assert pd.api.types.is_float_dtype(anomaly_df['amount'])
        assert pd.api.types.is_integer_dtype(anomaly_df['votes'])
        assert pd.api.types.is_float_dtype(anomaly_df['severity'])
        
        if len(anomaly_df) > 0:
            assert all(0 <= s <= 1 for s in anomaly_df['severity'])
    
    def test_anomaly_report_fields(self, temp_output_dir):
        """Test that the anomaly report CSV has all required fields and valid values"""
        df = generate(
            start='2023-01-01',
            end='2023-01-20',
            seed=123,
            n_customers=30
        )
        
        input_file = os.path.join(str(temp_output_dir), 'test_transactions.csv')
        df.to_csv(input_file, index=False)
        
        from detect_anomalies import run_models
        loaded_df = load(input_file)
        cleaned_df = clean(loaded_df)
        engineered_df = feature_engineer(cleaned_df)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(
            engineered_df, contamination=0.05, random_state=42
        )
        
        out = engineered_df.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags.astype(int) if isinstance(z_flags, np.ndarray) else z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0
        
        output_file = os.path.join(str(temp_output_dir), 'anomalies.csv')
        anomalies = out[out["votes"] >= 2].sort_values(["severity"], ascending=False)
        anomalies.to_csv(output_file, index=False)
        
        result_df = pd.read_csv(output_file)
        
        required_columns = [
            'tx_id', 'date', 'customer_id', 'category', 'amount',
            'iso_label', 'lof_label', 'zscore_label', 'votes', 'severity'
        ]
        
        for col in required_columns:
            assert col in result_df.columns, f"Required column missing: {col}"
        
        if len(result_df) > 0:
            assert all(result_df['severity'] >= -1e-9)
            assert all(result_df['severity'] <= 1.000001)
            assert all(result_df['votes'] >= 2)
            assert all(result_df['votes'] <= 3)
            assert all(result_df['iso_label'].isin([0, 1]))
            assert all(result_df['lof_label'].isin([0, 1]))
            assert all(result_df['zscore_label'].isin([0, 1]))
    
    def test_pipeline_consistency(self, temp_output_dir):
        """Test that the pipeline produces consistent results with same seed"""
        df1 = generate(start='2023-01-01', end='2023-01-07', seed=42, n_customers=10)
        input_file1 = os.path.join(str(temp_output_dir), 'test1.csv')
        df1.to_csv(input_file1, index=False)
        
        df2 = generate(start='2023-01-01', end='2023-01-07', seed=42, n_customers=10)
        input_file2 = os.path.join(str(temp_output_dir), 'test2.csv')
        df2.to_csv(input_file2, index=False)
        
        pd.testing.assert_frame_equal(df1, df2)
        
        from detect_anomalies import run_models
        loaded_df = load(input_file1)
        cleaned_df = clean(loaded_df)
        engineered_df = feature_engineer(cleaned_df)
        
        result1 = run_models(engineered_df, contamination=0.05, random_state=42)
        result2 = run_models(engineered_df, contamination=0.05, random_state=42)
        
        np.testing.assert_array_equal(result1[0], result2[0])
        np.testing.assert_array_equal(result1[1], result2[1])
        np.testing.assert_array_equal(result1[2], result2[2])
        np.testing.assert_array_equal(result1[3], result2[3])
