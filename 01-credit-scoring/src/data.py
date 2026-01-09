"""
Credit Scoring - Data Module
Loads and prepares German Credit Dataset
"""
import pandas as pd
import numpy as np
from pathlib import Path

def load_german_credit():
    """Load German Credit Dataset or create synthetic data"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'age': np.random.randint(18, 75, n_samples),
        'credit_amount': np.random.randint(250, 18424, n_samples),
        'duration': np.random.randint(4, 72, n_samples),
        'num_credits': np.random.randint(1, 4, n_samples),
        'employment_years': np.random.randint(1, 4, n_samples),
        'purpose': np.random.choice(['car', 'furniture', 'radio/tv'], n_samples),
        'checking_status': np.random.choice(['no_account', '<0', '0<=x<200', '>=200'], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create target with realistic logic
    default_prob = (
        (df['age'] < 25) * 0.2 +
        (df['credit_amount'] > 15000) * 0.15 +
        (df['duration'] > 48) * 0.1
    )
    
    df['default'] = (np.random.random(n_samples) < default_prob).astype(int)
    df['date'] = pd.date_range('2023-01-01', periods=n_samples, freq='D')
    
    return df

def temporal_split(df, train_ratio=0.7, val_ratio=0.15):
    """Temporal split to avoid data leakage"""
    df_sorted = df.sort_values('date').reset_index(drop=True)
    n = len(df_sorted)
    
    train_idx = int(n * train_ratio)
    val_idx = int(n * (train_ratio + val_ratio))
    
    return (df_sorted.iloc[:train_idx], 
            df_sorted.iloc[train_idx:val_idx], 
            df_sorted.iloc[val_idx:])
