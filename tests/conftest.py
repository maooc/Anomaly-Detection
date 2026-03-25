import sys
import os
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))

@pytest.fixture
def tiny_transactions():
    return pd.DataFrame({
        "tx_id": ["20240101-0000001", "20240101-0000002", "20240101-0000003", "20240102-0000004", "20240102-0000005"],
        "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
        "customer_id": [1, 2, 1, 3, 2],
        "category": ["Electronics", "Grocery", "Home", "Beauty", "Toys"],
        "amount": [150.0, 25.5, 80.0, 45.0, 5000.0]
    })

@pytest.fixture
def transactions_with_anomalies():
    return pd.DataFrame({
        "tx_id": ["20240101-0000001", "20240101-0000002", "20240101-0000003", "20240101-0000004", "20240101-0000005"],
        "date": pd.to_datetime(["2024-01-01"] * 5),
        "customer_id": [1, 1, 1, 1, 1],
        "category": ["Electronics", "Electronics", "Electronics", "Electronics", "Electronics"],
        "amount": [100.0, 105.0, 98.0, 5000.0, -10.0]
    })

@pytest.fixture
def transactions_with_duplicates():
    return pd.DataFrame({
        "tx_id": ["20240101-0000001", "20240101-0000001", "20240101-0000002"],
        "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-01"]),
        "customer_id": [1, 1, 2],
        "category": ["Electronics", "Electronics", "Grocery"],
        "amount": [100.0, 100.0, 50.0]
    })

@pytest.fixture
def transactions_for_rolling():
    dates = pd.date_range(start="2024-01-01", periods=10, freq="D")
    return pd.DataFrame({
        "tx_id": [f"2024010{i}-000000{i}" for i in range(10)],
        "date": dates,
        "customer_id": [1] * 10,
        "category": ["Electronics"] * 10,
        "amount": [100.0, 105.0, 98.0, 102.0, 110.0, 95.0, 108.0, 5000.0, 103.0, 101.0]
    })

@pytest.fixture
def tiny_transactions_csv(tmp_path, tiny_transactions):
    csv_path = tmp_path / "tiny_transactions.csv"
    tiny_transactions.to_csv(csv_path, index=False)
    return str(csv_path)

@pytest.fixture
def fixed_seed():
    return 42

@pytest.fixture
def expected_columns():
    return ["tx_id", "date", "customer_id", "category", "amount"]
