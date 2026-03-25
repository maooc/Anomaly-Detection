"""
Tiny fixture data generator for tests.
使用固定 seed 确保结果可复现。
"""
import pandas as pd
import numpy as np


def generate_tiny_fixture(seed: int = 42) -> pd.DataFrame:
    """
    生成一个极小的测试数据集（20条记录）
    
    Args:
        seed: 随机种子，默认为42
        
    Returns:
        DataFrame with columns: tx_id, date, customer_id, category, amount
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2024-01-01", periods=5, freq="D")
    rows = []
    
    categories = ["Electronics", "Home", "Beauty", "Toys", "Grocery"]
    
    for d in dates:
        for _ in range(4):
            tx_id = f"{d.strftime('%Y%m%d')}-{rng.integers(1000, 9999)}"
            cust = int(rng.integers(1, 6))
            cat = rng.choice(categories)
            amount = float(np.round(rng.uniform(10, 200), 2))
            rows.append([tx_id, d.date(), cust, cat, amount])
    
    df = pd.DataFrame(rows, columns=["tx_id", "date", "customer_id", "category", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def generate_with_known_anomalies(seed: int = 42) -> pd.DataFrame:
    """
    生成包含已知异常的数据集，用于验证检测逻辑
    
    包含以下异常：
    - 极端高金额 (5000.0)
    - 零金额 (0.0)
    - 负金额 (-50.0)
    """
    data = {
        "tx_id": [
            "20240101-0001", "20240101-0002", "20240101-0003",
            "20240101-0004", "20240101-0005", "20240101-0006",
            "20240102-0001", "20240102-0002", "20240102-0003",
            "20240102-0004", "20240102-0005", "20240102-0006",
        ],
        "date": pd.to_datetime([
            "2024-01-01", "2024-01-01", "2024-01-01",
            "2024-01-01", "2024-01-01", "2024-01-01",
            "2024-01-02", "2024-01-02", "2024-01-02",
            "2024-01-02", "2024-01-02", "2024-01-02",
        ]),
        "customer_id": [1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2],
        "category": [
            "Electronics", "Electronics", "Electronics",
            "Grocery", "Grocery", "Grocery",
            "Electronics", "Electronics", "Electronics",
            "Grocery", "Grocery", "Grocery",
        ],
        "amount": [
            100.0, 105.0, 98.0,      # 正常 Electronics
            50.0, 52.0, 48.0,        # 正常 Grocery
            102.0, 5000.0, 99.0,     # 包含极端值
            51.0, 0.0, -50.0,        # 包含零和负值
        ]
    }
    return pd.DataFrame(data)


def save_fixtures():
    """保存 fixtures 到 CSV 文件"""
    import os
    
    fixture_dir = os.path.dirname(os.path.abspath(__file__))
    
    tiny = generate_tiny_fixture(seed=42)
    tiny.to_csv(os.path.join(fixture_dir, "tiny_transactions.csv"), index=False)
    
    with_anomalies = generate_with_known_anomalies(seed=42)
    with_anomalies.to_csv(os.path.join(fixture_dir, "known_anomalies.csv"), index=False)
    
    print(f"Fixtures saved to {fixture_dir}")


if __name__ == "__main__":
    save_fixtures()
