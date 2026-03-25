"""Unit tests for generate_transactions.py module"""
import os
import pytest
import pandas as pd
import numpy as np
from generate_transactions import generate, CATEGORIES


class TestDataGenerator:
    """Tests for the transaction data generator"""
    
    def test_generate_returns_dataframe(self):
        """Test that generate returns a pandas DataFrame"""
        df = generate(start='2023-01-01', end='2023-01-03', seed=42, n_customers=10)
        assert isinstance(df, pd.DataFrame)
    
    def test_generate_has_correct_columns(self):
        """Test that generated DataFrame has correct columns"""
        df = generate(start='2023-01-01', end='2023-01-03', seed=42, n_customers=10)
        expected_columns = ['tx_id', 'date', 'customer_id', 'category', 'amount']
        assert list(df.columns) == expected_columns
    
    def test_generate_column_types(self):
        """Test that generated columns have correct data types"""
        df = generate(start='2023-01-01', end='2023-01-03', seed=42, n_customers=10)
        
        assert pd.api.types.is_object_dtype(df['tx_id'])
        assert pd.api.types.is_datetime64_any_dtype(df['date'])
        assert pd.api.types.is_integer_dtype(df['customer_id'])
        assert pd.api.types.is_object_dtype(df['category'])
        assert pd.api.types.is_float_dtype(df['amount'])
    
    def test_generate_no_empty_values(self):
        """Test that generated DataFrame has no null/empty values"""
        df = generate(start='2023-01-01', end='2023-01-05', seed=42, n_customers=10)
        
        assert not df['tx_id'].isna().any()
        assert not df['date'].isna().any()
        assert not df['customer_id'].isna().any()
        assert not df['category'].isna().any()
        assert not df['amount'].isna().any()
    
    def test_generate_tx_id_format(self):
        """Test that tx_id follows the expected format"""
        df = generate(start='2023-01-01', end='2023-01-03', seed=42, n_customers=10)
        
        for tx_id in df['tx_id']:
            assert len(tx_id) == 16
            assert tx_id[8] == '-'
            date_part = tx_id[:8]
            assert len(date_part) == 8
            assert date_part.isdigit()
    
    def test_generate_categories_valid(self):
        """Test that all categories are from the expected list"""
        df = generate(start='2023-01-01', end='2023-01-05', seed=42, n_customers=10)
        
        for category in df['category']:
            assert category in CATEGORIES
    
    def test_generate_customer_id_range(self):
        """Test that customer_id is within valid range"""
        n_customers = 10
        df = generate(start='2023-01-01', end='2023-01-05', seed=42, n_customers=n_customers)
        
        assert df['customer_id'].min() >= 1
        assert df['customer_id'].max() <= n_customers
    
    def test_generate_amount_positive_mostly(self):
        """Test that most amounts are positive"""
        df = generate(start='2023-01-01', end='2023-01-10', seed=42, n_customers=10)
        
        positive_ratio = (df['amount'] > 0).mean()
        assert positive_ratio > 0.9
    
    def test_generate_reproducible_with_seed(self):
        """Test that using the same seed produces identical results"""
        df1 = generate(start='2023-01-01', end='2023-01-03', seed=42, n_customers=10)
        df2 = generate(start='2023-01-01', end='2023-01-03', seed=42, n_customers=10)
        
        pd.testing.assert_frame_equal(df1, df2)
    
    def test_generate_different_seeds_different_results(self):
        """Test that different seeds produce different results"""
        df1 = generate(start='2023-01-01', end='2023-01-03', seed=42, n_customers=10)
        df2 = generate(start='2023-01-01', end='2023-01-03', seed=123, n_customers=10)
        
        with pytest.raises(AssertionError):
            pd.testing.assert_frame_equal(df1, df2)
    
    def test_generate_date_range(self):
        """Test that generated dates fall within the specified range"""
        start_date = '2023-01-01'
        end_date = '2023-01-05'
        df = generate(start=start_date, end=end_date, seed=42, n_customers=10)
        
        min_date = df['date'].min()
        max_date = df['date'].max()
        
        assert min_date >= pd.to_datetime(start_date)
        assert max_date <= pd.to_datetime(end_date)
    
    def test_generate_small_dataset(self):
        """Test generating a very small dataset"""
        df = generate(start='2023-01-01', end='2023-01-01', seed=42, n_customers=5)
        assert len(df) > 0
        assert all(df['date'] == pd.to_datetime('2023-01-01'))
    
    def test_generate_anomalies_present(self):
        """Test that generated data contains some anomalous transactions"""
        df = generate(start='2023-01-01', end='2023-02-01', seed=42, n_customers=100)
        
        high_value_electronics = df[(df['category'] == 'Electronics') & (df['amount'] > 1000)]
        zero_or_negative = df[df['amount'] <= 0]
        
        assert len(high_value_electronics) > 0 or len(zero_or_negative) > 0
