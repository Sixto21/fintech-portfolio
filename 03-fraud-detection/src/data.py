"""
Fraud Detection - Data Module
"""
import pandas as pd
import numpy as np

def generate_fraud_data(n_samples=10000):
    """Generate synthetic fraud data"""
    np.random.seed(42)
    
    data = {
        'user_id': np.random.randint(1000, 10000, n_samples),
        'amount': np.random.exponential(150, n_samples),
        'merchant': np.random.randint(100, 1000, n_samples),
        'hour': np.random.randint(0, 24, n_samples),
        'is_weekend': np.random.choice([0, 1], n_samples),
        'is_international': np.random.choice([0, 1], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Create fraud with realistic patterns
    fraud_prob = (
        (df['amount'] > 500) * 0.15 +
        (df['hour'] > 23) * 0.1 +
        (df['is_international'] == 1) * 0.2
    )
    
    df['fraud'] = (np.random.random(n_samples) < fraud_prob).astype(int)
    df['date'] = pd.date_range('2023-01-01', periods=n_samples, freq='H')
    
    return df

def temporal_split(df, train_ratio=0.7, val_ratio=0.15):
    """Temporal split"""
    df_sorted = df.sort_values('date').reset_index(drop=True)
    n = len(df_sorted)
    
    train_idx = int(n * train_ratio)
    val_idx = int(n * (train_ratio + val_ratio))
    
    return (df_sorted.iloc[:train_idx], 
            df_sorted.iloc[train_idx:val_idx], 
            df_sorted.iloc[val_idx:])
