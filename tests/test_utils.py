"""Unit tests for utils.py module"""
import pytest
import pandas as pd
import numpy as np
from utils import clean, feature_engineer, zscore_flags


class TestCleanFunction:
    """Tests for the clean() function"""
    
    def test_clean_removes_duplicates(self):
        """Test that clean removes duplicate tx_id entries"""
        data = {
            'tx_id': ['tx1', 'tx2', 'tx1', 'tx3'],
            'date': pd.to_datetime(['2023-01-01'] * 4),
            'customer_id': [1, 2, 1, 3],
            'category': ['Electronics', 'Home', 'Electronics', 'Beauty'],
            'amount': [100.0, 50.0, 100.0, 30.0]
        }
        df = pd.DataFrame(data)
        
        result = clean(df)
        assert len(result) == 3
        assert result['tx_id'].nunique() == 3
        assert set(result['tx_id']) == {'tx1', 'tx2', 'tx3'}
    
    def test_clean_filters_negative_amounts(self):
        """Test that clean filters out amounts <= -1000"""
        data = {
            'tx_id': [f'tx{i}' for i in range(5)],
            'date': pd.to_datetime(['2023-01-01'] * 5),
            'customer_id': [1, 2, 3, 4, 5],
            'category': ['Electronics'] * 5,
            'amount': [100.0, -500.0, 50.0, -1500.0, 200.0]
        }
        df = pd.DataFrame(data)
        
        result = clean(df)
        assert len(result) == 4
        assert -1500.0 not in result['amount'].values
        assert all(result['amount'] > -1000)
    
    def test_clean_returns_copy(self):
        """Test that clean returns a copy of the DataFrame"""
        data = {
            'tx_id': ['tx1'],
            'date': pd.to_datetime(['2023-01-01']),
            'customer_id': [1],
            'category': ['Electronics'],
            'amount': [100.0]
        }
        df = pd.DataFrame(data)
        
        result = clean(df)
        assert result is not df
        assert id(result) != id(df)


class TestFeatureEngineer:
    """Tests for the feature_engineer() function"""
    
    def test_feature_engineer_adds_dayofweek(self, tiny_transactions_df):
        """Test that feature_engineer adds dayofweek column"""
        df = clean(tiny_transactions_df)
        result = feature_engineer(df)
        
        assert 'dayofweek' in result.columns
        assert result['dayofweek'].dtype == np.int32 or result['dayofweek'].dtype == np.int64
        assert all(0 <= d <= 6 for d in result['dayofweek'])
    
    def test_feature_engineer_adds_month(self, tiny_transactions_df):
        """Test that feature_engineer adds month column"""
        df = clean(tiny_transactions_df)
        result = feature_engineer(df)
        
        assert 'month' in result.columns
        assert result['month'].dtype == np.int32 or result['month'].dtype == np.int64
        assert all(1 <= m <= 12 for m in result['month'])
    
    def test_feature_engineer_adds_rolling_features(self, tiny_transactions_df):
        """Test that feature_engineer adds rolling mean, std, and zscore columns"""
        df = clean(tiny_transactions_df)
        result = feature_engineer(df)
        
        assert 'roll_mean_7' in result.columns
        assert 'roll_std_7' in result.columns
        assert 'zscore_7' in result.columns
    
    def test_feature_engineer_handles_single_customer(self):
        """Test feature_engineer with a single customer"""
        data = {
            'tx_id': [f'tx{i}' for i in range(5)],
            'date': pd.date_range('2023-01-01', periods=5),
            'customer_id': [1] * 5,
            'category': ['Electronics'] * 5,
            'amount': [100.0, 110.0, 90.0, 105.0, 95.0]
        }
        df = pd.DataFrame(data)
        
        result = feature_engineer(df)
        assert len(result) == 5
        assert not result['roll_mean_7'].isna().any()
        assert not result['roll_std_7'].isna().any()
    
    def test_feature_engineer_fills_na_std(self):
        """Test that roll_std_7 NA values are filled with 0"""
        data = {
            'tx_id': ['tx1', 'tx2'],
            'date': pd.date_range('2023-01-01', periods=2),
            'customer_id': [1, 1],
            'category': ['Electronics', 'Electronics'],
            'amount': [100.0, 100.0]
        }
        df = pd.DataFrame(data)
        
        result = feature_engineer(df)
        assert result['roll_std_7'].iloc[0] == 0.0


class TestZscoreFlags:
    """Tests for the zscore_flags() function"""
    
    def test_zscore_flags_returns_series(self, engineered_df):
        """Test that zscore_flags returns a boolean Series"""
        result = zscore_flags(engineered_df)
        assert isinstance(result, pd.Series)
        assert result.dtype == bool
    
    def test_zscore_flags_catches_high_zscores(self):
        """Test that zscore_flags catches entries with high z-scores"""
        data = {
            'zscore_7': [0.0, 1.0, 2.0, 3.0, 4.0, -4.0],
            'amount': [100.0] * 6
        }
        df = pd.DataFrame(data)
        
        result = zscore_flags(df, th=3.5)
        assert result.tolist() == [False, False, False, False, True, True]
    
    def test_zscore_flags_catches_non_positive_amounts(self):
        """Test that zscore_flags catches amounts <= 0"""
        data = {
            'zscore_7': [0.0, 0.0, 0.0],
            'amount': [100.0, 0.0, -50.0]
        }
        df = pd.DataFrame(data)
        
        result = zscore_flags(df)
        assert result.tolist() == [False, True, True]
    
    def test_zscore_flags_custom_threshold(self):
        """Test zscore_flags with custom threshold"""
        data = {
            'zscore_7': [0.0, 2.0, 3.0, 4.0],
            'amount': [100.0] * 4
        }
        df = pd.DataFrame(data)
        
        result = zscore_flags(df, th=2.5)
        assert result.tolist() == [False, False, True, True]
