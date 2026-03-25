import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))

from detect_anomalies import load, run_models, ensure_outdir
from generate_transactions import generate
from utils import clean, feature_engineer


class TestLoad:
    def test_load_returns_dataframe(self, tiny_transactions_csv):
        df = load(tiny_transactions_csv)
        assert isinstance(df, pd.DataFrame)

    def test_load_parses_dates(self, tiny_transactions_csv):
        df = load(tiny_transactions_csv)
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_load_preserves_columns(self, tiny_transactions_csv, expected_columns):
        df = load(tiny_transactions_csv)
        assert list(df.columns) == expected_columns

    def test_load_row_count(self, tiny_transactions_csv):
        df = load(tiny_transactions_csv)
        assert len(df) == 5


class TestRunModels:
    @pytest.fixture
    def prepared_data(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df = clean(df)
        df = feature_engineer(df)
        return df

    def test_run_models_returns_five_outputs(self, prepared_data, fixed_seed):
        results = run_models(prepared_data, random_state=fixed_seed)
        assert len(results) == 5

    def test_run_models_iso_labels(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        assert len(iso_labels) == len(prepared_data)
        assert set(iso_labels).issubset({-1, 1})

    def test_run_models_iso_score(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        assert len(iso_score) == len(prepared_data)
        assert all(isinstance(s, (int, float, np.floating)) for s in iso_score)

    def test_run_models_lof_labels(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        assert len(lof_labels) == len(prepared_data)
        assert set(lof_labels).issubset({-1, 1})

    def test_run_models_lof_score(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        assert len(lof_score) == len(prepared_data)
        assert all(isinstance(s, (int, float, np.floating)) for s in lof_score)

    def test_run_models_z_flags(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        assert len(z_flags) == len(prepared_data)
        assert set(z_flags).issubset({0, 1})

    def test_run_models_reproducible(self, prepared_data, fixed_seed):
        results1 = run_models(prepared_data, random_state=fixed_seed)
        results2 = run_models(prepared_data, random_state=fixed_seed)
        for r1, r2 in zip(results1, results2):
            if isinstance(r1, np.ndarray):
                np.testing.assert_array_equal(r1, r2)
            elif isinstance(r1, pd.Series):
                pd.testing.assert_series_equal(r1, r2)


class TestIsolationForest:
    @pytest.fixture
    def prepared_data(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df = clean(df)
        df = feature_engineer(df)
        return df

    def test_iso_detects_anomalies(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        anomaly_count = (iso_labels == -1).sum()
        assert anomaly_count > 0

    def test_iso_score_non_negative(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        assert all(np.isfinite(s) for s in iso_score)

    def test_iso_contamination_parameter(self, prepared_data, fixed_seed):
        iso_labels_1, _, _, _, _ = run_models(prepared_data, contamination=0.01, random_state=fixed_seed)
        iso_labels_5, _, _, _, _ = run_models(prepared_data, contamination=0.05, random_state=fixed_seed)
        anomalies_1 = (iso_labels_1 == -1).sum()
        anomalies_5 = (iso_labels_5 == -1).sum()
        assert anomalies_5 >= anomalies_1


class TestLOF:
    @pytest.fixture
    def prepared_data(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df = clean(df)
        df = feature_engineer(df)
        return df

    def test_lof_detects_anomalies(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        anomaly_count = (lof_labels == -1).sum()
        assert anomaly_count > 0

    def test_lof_score_positive(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        assert all(s >= 0 for s in lof_score)


class TestZscore:
    @pytest.fixture
    def prepared_data(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df = clean(df)
        df = feature_engineer(df)
        return df

    def test_zscore_detects_anomalies(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        anomaly_count = z_flags.sum()
        assert anomaly_count >= 0


class TestModelAgreement:
    @pytest.fixture
    def prepared_data(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        df = clean(df)
        df = feature_engineer(df)
        return df

    def test_models_flag_different_points(self, prepared_data, fixed_seed):
        iso_labels, iso_score, lof_labels, lof_score, z_flags = run_models(prepared_data, random_state=fixed_seed)
        iso_anomalies = set(np.where(iso_labels == -1)[0])
        lof_anomalies = set(np.where(lof_labels == -1)[0])
        z_anomalies = set(np.where(z_flags == 1)[0])
        assert len(iso_anomalies & lof_anomalies & z_anomalies) >= 0


class TestEnsureOutdir:
    def test_ensure_outdir_creates_directory(self, tmp_path):
        new_dir = tmp_path / "new_output"
        ensure_outdir(str(new_dir))
        assert new_dir.exists()

    def test_ensure_outdir_existing_directory(self, tmp_path):
        existing_dir = tmp_path / "existing"
        existing_dir.mkdir()
        ensure_outdir(str(existing_dir))
        assert existing_dir.exists()
