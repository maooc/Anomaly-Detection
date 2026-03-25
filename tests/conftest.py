import os
import sys

# Set matplotlib backend before any other imports to avoid GUI/pyparsing issues
import matplotlib
matplotlib.use('Agg')

import pytest
import pandas as pd
import numpy as np

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Add data directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'data'))

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), 'fixtures')

@pytest.fixture(scope="session")
def tiny_transactions_path():
    """Path to tiny transactions CSV file"""
    return os.path.join(FIXTURES_DIR, 'tiny_transactions.csv')

@pytest.fixture(scope="session")
def tiny_transactions_df(tiny_transactions_path):
    """Load tiny transactions DataFrame"""
    return pd.read_csv(tiny_transactions_path, parse_dates=['date'])

@pytest.fixture(scope="session")
def sample_transactions_df():
    """Generate a small sample DataFrame for testing"""
    rng = np.random.default_rng(seed=42)
    dates = pd.date_range(start='2023-01-01', end='2023-01-10', freq='D')
    rows = []
    
    for d in dates:
        tx_id = f"{d.strftime('%Y%m%d')}-{rng.integers(1_000_000, 9_999_999)}"
        cust = int(rng.integers(1, 6))
        cat = rng.choice(["Electronics", "Home", "Beauty", "Toys", "Grocery"])
        amount = float(np.round(np.exp(rng.normal(3.0, 0.5)), 2))
        rows.append([tx_id, d, cust, cat, amount])
    
    df = pd.DataFrame(rows, columns=["tx_id", "date", "customer_id", "category", "amount"])
    return df

@pytest.fixture(scope="session")
def engineered_df(tiny_transactions_df):
    """DataFrame after feature engineering"""
    from utils import clean, feature_engineer
    df = clean(tiny_transactions_df)
    return feature_engineer(df)

@pytest.fixture(scope="session")
def temp_output_dir(tmp_path_factory):
    """Temporary directory for test outputs"""
    return tmp_path_factory.mktemp("test_outputs")
