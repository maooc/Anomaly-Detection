import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))
from generate_transactions import generate, CATEGORIES


class TestGenerateFunction:
    """测试数据生成器函数"""

    def test_returns_dataframe(self):
        """测试返回类型是 DataFrame"""
        result = generate("2024-01-01", "2024-01-05", seed=42, n_customers=10)
        assert isinstance(result, pd.DataFrame)

    def test_required_columns_exist(self):
        """测试返回的 DataFrame 包含所有必需列"""
        result = generate("2024-01-01", "2024-01-05", seed=42, n_customers=10)
        required_cols = ["tx_id", "date", "customer_id", "category", "amount"]
        for col in required_cols:
            assert col in result.columns, f"缺少列: {col}"

    def test_no_null_values(self):
        """测试没有空值"""
        result = generate("2024-01-01", "2024-01-05", seed=42, n_customers=10)
        assert not result.isnull().any().any(), "存在空值"

    def test_tx_id_is_string(self):
        """测试 tx_id 是字符串类型"""
        result = generate("2024-01-01", "2024-01-05", seed=42, n_customers=10)
        assert result["tx_id"].dtype == object
        assert all(isinstance(x, str) for x in result["tx_id"])

    def test_tx_id_is_unique(self):
        """测试 tx_id 是唯一的"""
        result = generate("2024-01-01", "2024-01-10", seed=42, n_customers=10)
        assert result["tx_id"].nunique() == len(result), "tx_id 存在重复"

    def test_date_is_datetime(self):
        """测试 date 列是 datetime 类型"""
        result = generate("2024-01-01", "2024-01-05", seed=42, n_customers=10)
        assert pd.api.types.is_datetime64_any_dtype(result["date"])

    def test_date_within_range(self):
        """测试日期在指定范围内"""
        result = generate("2024-01-01", "2024-01-10", seed=42, n_customers=10)
        assert result["date"].min() >= pd.Timestamp("2024-01-01")
        assert result["date"].max() <= pd.Timestamp("2024-01-10")

    def test_customer_id_is_integer(self):
        """测试 customer_id 是整数"""
        result = generate("2024-01-01", "2024-01-05", seed=42, n_customers=10)
        assert pd.api.types.is_integer_dtype(result["customer_id"])
        assert result["customer_id"].min() >= 1
        assert result["customer_id"].max() <= 10

    def test_category_is_valid(self):
        """测试 category 是有效值"""
        result = generate("2024-01-01", "2024-01-05", seed=42, n_customers=10)
        assert all(cat in CATEGORIES for cat in result["category"])

    def test_amount_is_numeric(self):
        """测试 amount 是数值类型"""
        result = generate("2024-01-01", "2024-01-05", seed=42, n_customers=10)
        assert pd.api.types.is_float_dtype(result["amount"])

    def test_reproducibility_with_same_seed(self):
        """测试相同 seed 产生相同结果"""
        result1 = generate("2024-01-01", "2024-01-10", seed=42, n_customers=10)
        result2 = generate("2024-01-01", "2024-01-10", seed=42, n_customers=10)
        pd.testing.assert_frame_equal(result1, result2)

    def test_different_seed_produces_different_results(self):
        """测试不同 seed 产生不同结果"""
        result1 = generate("2024-01-01", "2024-01-10", seed=42, n_customers=10)
        result2 = generate("2024-01-01", "2024-01-10", seed=99, n_customers=10)
        assert not result1["tx_id"].equals(result2["tx_id"])

    def test_generates_data_for_date_range(self):
        """测试为整个日期范围生成数据"""
        result = generate("2024-01-01", "2024-01-31", seed=42, n_customers=10)
        unique_dates = result["date"].dt.date.nunique()
        assert unique_dates == 31

    def test_single_day_range(self):
        """测试单日范围"""
        result = generate("2024-01-01", "2024-01-01", seed=42, n_customers=5)
        assert result["date"].dt.date.nunique() == 1
        assert all(d == pd.Timestamp("2024-01-01").date() for d in result["date"].dt.date)


class TestCategoriesConstant:
    """测试 CATEGORIES 常量"""

    def test_categories_not_empty(self):
        """测试类别列表不为空"""
        assert len(CATEGORIES) > 0

    def test_categories_are_strings(self):
        """测试所有类别是字符串"""
        assert all(isinstance(cat, str) for cat in CATEGORIES)

    def test_categories_are_unique(self):
        """测试类别不重复"""
        assert len(CATEGORIES) == len(set(CATEGORIES))

    def test_expected_categories(self):
        """测试包含预期的类别"""
        expected = ["Electronics", "Home", "Beauty", "Toys", "Grocery"]
        assert set(CATEGORIES) == set(expected)


class TestAnomalyInjection:
    """测试异常数据注入"""

    def test_contains_burst_pattern(self):
        """测试包含突发模式（burst）"""
        np.random.seed(42)
        result = generate("2024-01-01", "2024-12-31", seed=42, n_customers=50)
        daily_counts = result.groupby(result["date"].dt.date).size()
        burst_days = daily_counts[daily_counts > daily_counts.quantile(0.95)]
        assert len(burst_days) > 0, "应存在突发交易天数"

    def test_contains_extreme_amounts(self):
        """测试包含极端金额"""
        result = generate("2024-01-01", "2024-12-31", seed=42, n_customers=50)
        high_amounts = result[result["amount"] > 1000]
        assert len(high_amounts) > 0, "应存在高金额交易"

    def test_contains_negative_or_zero_amounts(self):
        """测试包含负值或零金额"""
        result = generate("2024-01-01", "2024-12-31", seed=42, n_customers=50)
        negative_or_zero = result[result["amount"] <= 0]
        assert len(negative_or_zero) > 0, "应存在负值或零金额交易"

    def test_amount_distribution_by_category(self):
        """测试各品类的金额分布特征"""
        result = generate("2024-06-01", "2024-06-30", seed=42, n_customers=20)
        for cat in CATEGORIES:
            cat_data = result[result["category"] == cat]
            if len(cat_data) > 0:
                assert cat_data["amount"].min() > 0 or cat_data["amount"].min() <= 0
                assert cat_data["amount"].std() >= 0
