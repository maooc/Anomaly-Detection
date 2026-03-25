"""Unit tests for detect_anomalies.py module"""
import os
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from detect_anomalies import (
    ensure_outdir,
    load,
    run_models,
    main as detect_main
)


class TestEnsureOutdir:
    """Tests for the ensure_outdir() function"""
    
    def test_ensure_outdir_creates_directory(self, tmp_path):
        """Test that ensure_outdir creates directory if it doesn't exist"""
        test_dir = os.path.join(tmp_path, 'test_output')
        assert not os.path.exists(test_dir)
        
        ensure_outdir(test_dir)
        assert os.path.exists(test_dir)
        assert os.path.isdir(test_dir)
    
    def test_ensure_outdir_already_exists(self, tmp_path):
        """Test that ensure_outdir works when directory already exists"""
        test_dir = os.path.join(tmp_path, 'test_output')
        os.makedirs(test_dir)
        assert os.path.exists(test_dir)
        
        ensure_outdir(test_dir)
        assert os.path.exists(test_dir)


class TestLoadFunction:
    """Tests for the load() function"""
    
    def test_load_reads_csv_with_dates(self, tiny_transactions_path):
        """Test that load reads CSV with proper date parsing"""
        df = load(tiny_transactions_path)
        
        assert isinstance(df, pd.DataFrame)
        assert pd.api.types.is_datetime64_any_dtype(df['date'])
        assert len(df) == 10
    
    def test_load_has_correct_columns(self, tiny_transactions_path):
        """Test that loaded DataFrame has correct columns"""
        df = load(tiny_transactions_path)
        expected_columns = ['tx_id', 'date', 'customer_id', 'category', 'amount']
        assert list(df.columns) == expected_columns


class TestRunModels:
    """Tests for the run_models() function"""
    
    def test_run_models_returns_tuples(self, engineered_df):
        """Test that run_models returns expected tuple of results"""
        result = run_models(engineered_df, contamination=0.1, random_state=42)
        
        assert len(result) == 5
        iso_labels, iso_score, lof_labels, lof_score, z_flags = result
        
        assert isinstance(iso_labels, np.ndarray)
        assert isinstance(iso_score, np.ndarray)
        assert isinstance(lof_labels, np.ndarray)
        assert isinstance(lof_score, np.ndarray)
        assert isinstance(z_flags, np.ndarray) or isinstance(z_flags, pd.Series)
    
    def test_run_models_label_shapes(self, engineered_df):
        """Test that run_models returns arrays of correct shape"""
        result = run_models(engineered_df, contamination=0.1, random_state=42)
        iso_labels, iso_score, lof_labels, lof_score, z_flags = result
        n_samples = len(engineered_df)
        
        assert iso_labels.shape == (n_samples,)
        assert iso_score.shape == (n_samples,)
        assert lof_labels.shape == (n_samples,)
        assert lof_score.shape == (n_samples,)
        if isinstance(z_flags, np.ndarray):
            assert z_flags.shape == (n_samples,)
        else:
            assert len(z_flags) == n_samples
    
    def test_run_models_isolation_forest_labels(self, engineered_df):
        """Test Isolation Forest labels are in expected format"""
        iso_labels, _, _, _, _ = run_models(engineered_df, contamination=0.1, random_state=42)
        assert set(iso_labels) <= {1, -1}
    
    def test_run_models_lof_labels(self, engineered_df):
        """Test LOF labels are in expected format"""
        _, _, lof_labels, _, _ = run_models(engineered_df, contamination=0.1, random_state=42)
        assert set(lof_labels) <= {1, -1}
    
    def test_run_models_z_flags_binary(self, engineered_df):
        """Test z_flags are binary (0 or 1)"""
        _, _, _, _, z_flags = run_models(engineered_df, contamination=0.1, random_state=42)
        
        if isinstance(z_flags, np.ndarray):
            assert set(z_flags) <= {0, 1}
        else:
            assert set(z_flags.values) <= {0, 1}
    
    def test_run_models_scores_non_negative_after_scaling(self, engineered_df):
        """Test that anomaly scores can be normalized to non-negative values"""
        _, iso_score, _, lof_score, _ = run_models(engineered_df, contamination=0.1, random_state=42)
        
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        
        assert all(s_iso >= 0)
        assert all(s_iso <= 1)
        assert all(s_lof >= 0)
        assert all(s_lof <= 1)
    
    def test_run_models_different_contamination(self, engineered_df):
        """Test run_models with different contamination values"""
        result_low = run_models(engineered_df, contamination=0.01, random_state=42)
        result_high = run_models(engineered_df, contamination=0.5, random_state=42)
        
        iso_low = (result_low[0] == -1).sum()
        iso_high = (result_high[0] == -1).sum()
        assert iso_high >= iso_low
    
    def test_run_models_random_state_reproducible(self, engineered_df):
        """Test that random_state ensures reproducible results"""
        result1 = run_models(engineered_df, contamination=0.1, random_state=42)
        result2 = run_models(engineered_df, contamination=0.1, random_state=42)
        
        np.testing.assert_array_equal(result1[0], result2[0])
        np.testing.assert_array_equal(result1[1], result2[1])
    
    def test_run_models_zscore_algorithm_works(self, engineered_df):
        """Test specifically that Z-score based algorithm produces results"""
        _, _, _, _, z_flags = run_models(engineered_df, contamination=0.1, random_state=42)
        
        assert isinstance(z_flags, (np.ndarray, pd.Series))
        assert len(z_flags) == len(engineered_df)


class TestMainWorkflow:
    """Tests for the main workflow of detect_anomalies"""
    
    def test_full_workflow_with_tiny_data(self, tiny_transactions_path, temp_output_dir):
        """Test the full anomaly detection workflow on tiny dataset"""
        from utils import clean, feature_engineer
        
        df = load(tiny_transactions_path)
        df = clean(df)
        df = feature_engineer(df)
        
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(
            df, contamination=0.1, random_state=42
        )
        
        out = df.copy()
        out["iso_label"] = (iso_labels == -1).astype(int)
        out["lof_label"] = (lof_labels == -1).astype(int)
        out["zscore_label"] = z_flags.astype(int) if isinstance(z_flags, np.ndarray) else z_flags
        out["votes"] = out[["iso_label", "lof_label", "zscore_label"]].sum(axis=1)
        
        expected_output_cols = ["iso_label", "lof_label", "zscore_label", "votes"]
        for col in expected_output_cols:
            assert col in out.columns
        
        assert all(0 <= v <= 3 for v in out["votes"])
        
        s_iso = (iso_score - iso_score.min()) / max(1e-9, (iso_score.max() - iso_score.min()))
        s_lof = (lof_score - lof_score.min()) / max(1e-9, (lof_score.max() - lof_score.min()))
        out["severity"] = (s_iso + s_lof) / 2.0
        
        assert "severity" in out.columns
        assert all(0 <= s <= 1 for s in out["severity"])
    
    @patch('detect_anomalies.argparse.ArgumentParser.parse_args')
    def test_main_function(self, mock_parse_args, tiny_transactions_path, temp_output_dir):
        """Test the main function with mocked arguments"""
        mock_args = MagicMock()
        mock_args.input = tiny_transactions_path
        mock_args.outdir = str(temp_output_dir)
        mock_args.contamination = 0.1
        mock_parse_args.return_value = mock_args
        
        with patch('sys.argv', ['detect_anomalies.py']):
            detect_main()
        
        output_file = os.path.join(str(temp_output_dir), 'anomalies.csv')
        assert os.path.exists(output_file)
        
        result_df = pd.read_csv(output_file)
        assert len(result_df) >= 0
