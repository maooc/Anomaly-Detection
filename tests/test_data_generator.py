import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))

from generate_transactions import generate, CATEGORIES


class TestGenerateBasic:
    def test_generate_returns_dataframe(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert isinstance(df, pd.DataFrame)

    def test_generate_has_expected_columns(self, fixed_seed, expected_columns):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert list(df.columns) == expected_columns

    def test_generate_date_range(self, fixed_seed):
        start_date = "2024-01-01"
        end_date = "2024-01-05"
        df = generate(start=start_date, end=end_date, seed=fixed_seed, n_customers=10)
        assert df["date"].min() >= pd.to_datetime(start_date)
        assert df["date"].max() <= pd.to_datetime(end_date)

    def test_generate_non_empty(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert len(df) > 0

    def test_generate_reproducible(self, fixed_seed):
        df1 = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        df2 = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        pd.testing.assert_frame_equal(df1, df2)

    def test_generate_different_seeds(self):
        df1 = generate(start="2024-01-01", end="2024-01-05", seed=42, n_customers=10)
        df2 = generate(start="2024-01-01", end="2024-01-05", seed=123, n_customers=10)
        assert not df1.equals(df2)


class TestGenerateColumnTypes:
    def test_tx_id_is_string(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert df["tx_id"].dtype == object

    def test_date_is_datetime(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_customer_id_is_integer(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert pd.api.types.is_integer_dtype(df["customer_id"])

    def test_category_is_string(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert df["category"].dtype == object

    def test_amount_is_float(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert pd.api.types.is_float_dtype(df["amount"])


class TestGenerateDataQuality:
    def test_no_null_values(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert df.isnull().sum().sum() == 0

    def test_tx_id_unique(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert df["tx_id"].nunique() == len(df)

    def test_customer_id_in_range(self, fixed_seed):
        n_customers = 10
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=n_customers)
        assert df["customer_id"].min() >= 1
        assert df["customer_id"].max() <= n_customers

    def test_category_valid(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        assert set(df["category"].unique()).issubset(set(CATEGORIES))

    def test_amount_positive_mostly(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=50)
        positive_ratio = (df["amount"] > 0).sum() / len(df)
        assert positive_ratio > 0.95


class TestGenerateAnomalies:
    def test_generates_extreme_purchases(self):
        df = generate(start="2024-01-01", end="2024-12-31", seed=42, n_customers=100)
        large_amounts = df[df["amount"] >= 1500]
        assert len(large_amounts) > 0

    def test_generates_negative_or_zero(self):
        df = generate(start="2024-01-01", end="2024-12-31", seed=42, n_customers=100)
        non_positive = df[df["amount"] <= 0]
        assert len(non_positive) > 0

    def test_generates_burst_transactions(self):
        df = generate(start="2024-01-01", end="2024-12-31", seed=42, n_customers=100)
        grocery_small = df[(df["category"] == "Grocery") & (df["amount"] < 20)]
        assert len(grocery_small) > 0


class TestGenerateTxIdFormat:
    def test_tx_id_format(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        for tx_id in df["tx_id"]:
            parts = tx_id.split("-")
            assert len(parts) == 2
            assert len(parts[0]) == 8
            assert parts[0].isdigit()
            assert parts[1].isdigit()

    def test_tx_id_date_matches(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        for _, row in df.iterrows():
            expected_prefix = row["date"].strftime("%Y%m%d")
            assert row["tx_id"].startswith(expected_prefix)


class TestGenerateScale:
    def test_small_date_range(self, fixed_seed):
        df = generate(start="2024-01-01", end="2024-01-01", seed=fixed_seed, n_customers=10)
        assert len(df) > 0
        assert len(df) < 1000

    def test_larger_date_range(self, fixed_seed):
        df_small = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        df_large = generate(start="2024-01-01", end="2024-01-31", seed=fixed_seed, n_customers=10)
        assert len(df_large) > len(df_small)

    def test_more_customers_more_transactions(self, fixed_seed):
        df_small = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=10)
        df_large = generate(start="2024-01-01", end="2024-01-05", seed=fixed_seed, n_customers=100)
        assert len(df_large) >= len(df_small)
