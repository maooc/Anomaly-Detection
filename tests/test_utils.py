import pytest
import pandas as pd
import numpy as np
from utils import clean, feature_engineer, zscore_flags


class TestCleanFunction:
    """测试 clean 函数"""

    def test_remove_duplicates_by_tx_id(self):
        """测试按 tx_id 去重"""
        df = pd.DataFrame({
            "tx_id": ["A", "A", "B", "C"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03"]),
            "customer_id": [1, 1, 2, 3],
            "category": ["Grocery", "Grocery", "Home", "Electronics"],
            "amount": [100.0, 100.0, 200.0, 300.0]
        })
        result = clean(df)
        assert len(result) == 3
        assert result["tx_id"].nunique() == 3

    def test_filter_negative_amount(self):
        """测试过滤小于 -1000 的金额"""
        df = pd.DataFrame({
            "tx_id": ["A", "B", "C", "D"],
            "date": pd.to_datetime(["2024-01-01"] * 4),
            "customer_id": [1, 2, 3, 4],
            "category": ["Grocery"] * 4,
            "amount": [100.0, -500.0, -1500.0, 50.0]
        })
        result = clean(df)
        assert len(result) == 3
        assert "C" not in result["tx_id"].values

    def test_preserve_valid_negative_amount(self):
        """测试保留 -1000 到 0 之间的金额"""
        df = pd.DataFrame({
            "tx_id": ["A", "B"],
            "date": pd.to_datetime(["2024-01-01", "2024-01-01"]),
            "customer_id": [1, 2],
            "category": ["Grocery", "Grocery"],
            "amount": [-999.0, -500.0]
        })
        result = clean(df)
        assert len(result) == 2

    def test_returns_copy(self):
        """测试返回的是副本而非原数据"""
        df = pd.DataFrame({
            "tx_id": ["A"],
            "date": pd.to_datetime(["2024-01-01"]),
            "customer_id": [1],
            "category": ["Grocery"],
            "amount": [100.0]
        })
        result = clean(df)
        result.iloc[0, 0] = "MODIFIED"
        assert df.iloc[0, 0] == "A"


class TestFeatureEngineerFunction:
    """测试 feature_engineer 函数"""

    def test_adds_dayofweek_column(self, tiny_transactions_df):
        """测试添加 dayofweek 列"""
        result = feature_engineer(tiny_transactions_df)
        assert "dayofweek" in result.columns
        assert result["dayofweek"].dtype in [np.int64, np.int32]
        assert result["dayofweek"].min() >= 0
        assert result["dayofweek"].max() <= 6

    def test_adds_month_column(self, tiny_transactions_df):
        """测试添加 month 列"""
        result = feature_engineer(tiny_transactions_df)
        assert "month" in result.columns
        assert result["month"].dtype in [np.int64, np.int32]
        assert result["month"].min() >= 1
        assert result["month"].max() <= 12

    def test_adds_roll_mean_7_column(self, tiny_transactions_df):
        """测试添加 roll_mean_7 列"""
        result = feature_engineer(tiny_transactions_df)
        assert "roll_mean_7" in result.columns
        assert result["roll_mean_7"].dtype == np.float64
        assert not result["roll_mean_7"].isna().any()

    def test_adds_roll_std_7_column(self, tiny_transactions_df):
        """测试添加 roll_std_7 列"""
        result = feature_engineer(tiny_transactions_df)
        assert "roll_std_7" in result.columns
        assert result["roll_std_7"].dtype == np.float64
        assert not result["roll_std_7"].isna().any()

    def test_adds_zscore_7_column(self, tiny_transactions_df):
        """测试添加 zscore_7 列"""
        result = feature_engineer(tiny_transactions_df)
        assert "zscore_7" in result.columns
        assert result["zscore_7"].dtype == np.float64

    def test_sorts_by_customer_and_date(self, tiny_transactions_df):
        """测试按 customer_id 和 date 排序"""
        result = feature_engineer(tiny_transactions_df)
        for cust_id in result["customer_id"].unique():
            cust_data = result[result["customer_id"] == cust_id]
            dates = cust_data["date"].tolist()
            assert dates == sorted(dates)

    def test_returns_copy(self, tiny_transactions_df):
        """测试返回的是副本"""
        original_cols = list(tiny_transactions_df.columns)
        result = feature_engineer(tiny_transactions_df)
        assert list(tiny_transactions_df.columns) == original_cols


class TestZscoreFlagsFunction:
    """测试 zscore_flags 函数"""

    def test_flags_high_zscore(self):
        """测试标记高 z-score 值"""
        df = pd.DataFrame({
            "zscore_7": [0.0, 1.0, 3.5, -3.5, 4.0, -4.0],
            "amount": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
        })
        result = zscore_flags(df, th=3.5)
        expected = pd.Series([False, False, True, True, True, True])
        pd.testing.assert_series_equal(result.reset_index(drop=True), expected.reset_index(drop=True))

    def test_flags_zero_amount(self):
        """测试标记零金额"""
        df = pd.DataFrame({
            "zscore_7": [0.0, 1.0, 2.0],
            "amount": [100.0, 0.0, 50.0]
        })
        result = zscore_flags(df, th=3.5)
        expected = pd.Series([False, True, False])
        pd.testing.assert_series_equal(result.reset_index(drop=True), expected.reset_index(drop=True))

    def test_flags_negative_amount(self):
        """测试标记负金额"""
        df = pd.DataFrame({
            "zscore_7": [0.0, 1.0, 2.0],
            "amount": [100.0, -10.0, 50.0]
        })
        result = zscore_flags(df, th=3.5)
        expected = pd.Series([False, True, False])
        pd.testing.assert_series_equal(result.reset_index(drop=True), expected.reset_index(drop=True))

    def test_custom_threshold(self):
        """测试自定义阈值"""
        df = pd.DataFrame({
            "zscore_7": [1.9, 2.0, 2.1],
            "amount": [100.0, 100.0, 100.0]
        })
        result = zscore_flags(df, th=2.0)
        expected = pd.Series([False, True, True])
        pd.testing.assert_series_equal(result.reset_index(drop=True), expected.reset_index(drop=True))

    def test_returns_series(self):
        """测试返回类型是 Series"""
        df = pd.DataFrame({
            "zscore_7": [0.0, 1.0, 2.0],
            "amount": [100.0, 100.0, 100.0]
        })
        result = zscore_flags(df)
        assert isinstance(result, pd.Series)
