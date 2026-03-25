import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import clean, feature_engineer, zscore_flags


class TestClean:
    def test_clean_removes_duplicates(self, transactions_with_duplicates):
        result = clean(transactions_with_duplicates)
        assert len(result) == 2
        assert result["tx_id"].nunique() == len(result)

    def test_clean_removes_extreme_negative(self):
        df = pd.DataFrame({
            "tx_id": ["001", "002", "003"],
            "date": pd.to_datetime(["2024-01-01"] * 3),
            "customer_id": [1, 2, 3],
            "category": ["Electronics"] * 3,
            "amount": [100.0, -2000.0, 50.0]
        })
        result = clean(df)
        assert len(result) == 2
        assert -2000.0 not in result["amount"].values

    def test_clean_keeps_small_negative(self):
        df = pd.DataFrame({
            "tx_id": ["001", "002"],
            "date": pd.to_datetime(["2024-01-01"] * 2),
            "customer_id": [1, 2],
            "category": ["Electronics"] * 2,
            "amount": [100.0, -50.0]
        })
        result = clean(df)
        assert len(result) == 2

    def test_clean_preserves_columns(self, tiny_transactions):
        result = clean(tiny_transactions)
        assert list(result.columns) == list(tiny_transactions.columns)

    def test_clean_returns_copy(self, tiny_transactions):
        result = clean(tiny_transactions)
        assert result is not tiny_transactions


class TestFeatureEngineer:
    def test_feature_engineer_adds_dayofweek(self, tiny_transactions):
        result = feature_engineer(tiny_transactions)
        assert "dayofweek" in result.columns
        assert result["dayofweek"].iloc[0] == 0

    def test_feature_engineer_adds_month(self, tiny_transactions):
        result = feature_engineer(tiny_transactions)
        assert "month" in result.columns
        assert result["month"].iloc[0] == 1

    def test_feature_engineer_adds_rolling_features(self, tiny_transactions):
        result = feature_engineer(tiny_transactions)
        assert "roll_mean_7" in result.columns
        assert "roll_std_7" in result.columns
        assert "zscore_7" in result.columns

    def test_feature_engineer_rolling_calculation(self, transactions_for_rolling):
        result = feature_engineer(transactions_for_rolling)
        assert result["roll_mean_7"].notna().all()
        assert result["roll_std_7"].notna().all()

    def test_feature_engineer_zscore_calculation(self, transactions_for_rolling):
        result = feature_engineer(transactions_for_rolling)
        assert result["zscore_7"].notna().all()
        large_amount_rows = result[result["amount"] == 5000.0]
        assert len(large_amount_rows) > 0
        assert abs(large_amount_rows["zscore_7"].iloc[0]) > 1

    def test_feature_engineer_preserves_row_count(self, tiny_transactions):
        result = feature_engineer(tiny_transactions)
        assert len(result) == len(tiny_transactions)

    def test_feature_engineer_sorts_by_customer_date(self, tiny_transactions):
        result = feature_engineer(tiny_transactions)
        sorted_check = result.sort_values(["customer_id", "date"])
        pd.testing.assert_frame_equal(result.reset_index(drop=True), sorted_check.reset_index(drop=True))


class TestZscoreFlags:
    def test_zscore_flags_extreme_values(self, transactions_for_rolling):
        df = feature_engineer(transactions_for_rolling)
        df = df.reset_index(drop=True)
        flags = zscore_flags(df, th=1.5)
        assert flags.sum() >= 1

    def test_zscore_flags_normal_values(self, transactions_for_rolling):
        df = feature_engineer(transactions_for_rolling)
        flags = zscore_flags(df, th=3.0)
        normal_idx = df[df["amount"] == 100.0].index[0]
        assert flags.loc[normal_idx] == False

    def test_zscore_flags_negative_amount(self):
        df = pd.DataFrame({
            "tx_id": ["001", "002"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "customer_id": [1, 1],
            "category": ["Electronics"] * 2,
            "amount": [100.0, -10.0]
        })
        df = feature_engineer(df)
        flags = zscore_flags(df)
        negative_idx = df[df["amount"] == -10.0].index[0]
        assert flags.loc[negative_idx] == True

    def test_zscore_flags_zero_amount(self):
        df = pd.DataFrame({
            "tx_id": ["001", "002"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "customer_id": [1, 1],
            "category": ["Electronics"] * 2,
            "amount": [100.0, 0.0]
        })
        df = feature_engineer(df)
        flags = zscore_flags(df)
        zero_idx = df[df["amount"] == 0.0].index[0]
        assert flags.loc[zero_idx] == True

    def test_zscore_flags_returns_series(self, tiny_transactions):
        df = feature_engineer(tiny_transactions)
        flags = zscore_flags(df)
        assert isinstance(flags, pd.Series)
        assert len(flags) == len(df)

    def test_zscore_flags_custom_threshold(self, transactions_for_rolling):
        df = feature_engineer(transactions_for_rolling)
        flags_low = zscore_flags(df, th=1.0)
        flags_high = zscore_flags(df, th=10.0)
        assert flags_low.sum() >= flags_high.sum()


class TestIntegration:
    def test_full_pipeline(self, tiny_transactions):
        cleaned = clean(tiny_transactions)
        featured = feature_engineer(cleaned)
        flags = zscore_flags(featured)
        
        assert len(cleaned) <= len(tiny_transactions)
        assert len(featured) == len(cleaned)
        assert len(flags) == len(featured)
        assert all(col in featured.columns for col in ["dayofweek", "month", "roll_mean_7", "roll_std_7", "zscore_7"])

    def test_pipeline_with_anomalies(self, transactions_with_anomalies):
        cleaned = clean(transactions_with_anomalies)
        featured = feature_engineer(cleaned)
        flags = zscore_flags(featured)
        
        assert flags.sum() >= 1
