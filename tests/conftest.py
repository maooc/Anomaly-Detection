import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))


@pytest.fixture(scope="session")
def tiny_transactions_df():
    """生成一个极小的测试数据集，用于快速单元测试"""
    rng = np.random.default_rng(42)
    dates = pd.date_range(start="2024-01-01", periods=10, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for _ in range(3):
            tx_id = f"{d.strftime('%Y%m%d')}-{rng.integers(1000, 9999)}"
            cust = int(rng.integers(1, 6))
            cat = rng.choice(["Electronics", "Home", "Beauty", "Toys", "Grocery"])
            amount = float(np.round(rng.uniform(10, 200), 2))
            rows.append([tx_id, d.date(), cust, cat, amount])
    df = pd.DataFrame(rows, columns=["tx_id", "date", "customer_id", "category", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="session")
def sample_with_anomalies_df():
    """包含已知异常的小数据集，用于验证异常检测逻辑"""
    data = {
        "tx_id": ["20240101-0001", "20240101-0002", "20240101-0003", "20240101-0004", "20240101-0005"],
        "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-01", "2024-01-01"]),
        "customer_id": [1, 1, 1, 2, 2],
        "category": ["Electronics", "Electronics", "Electronics", "Grocery", "Grocery"],
        "amount": [100.0, 105.0, 98.0, 50.0, 5000.0]  # 最后一个金额是极端值
    }
    return pd.DataFrame(data)


@pytest.fixture(scope="session")
def fixture_dir():
    """返回 fixtures 目录路径"""
    return os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="function")
def temp_output_dir(tmp_path):
    """为每个测试函数提供临时输出目录"""
    return tmp_path / "outputs"


@pytest.fixture(scope="function")
def temp_input_file(tmp_path):
    """为每个测试函数提供临时输入文件路径"""
    return tmp_path / "test_transactions.csv"
