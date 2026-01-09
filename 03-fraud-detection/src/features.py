"""
Fraud Detection - Features Module
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

class FraudFeatureEngineer:
    """Feature engineering for fraud detection"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit_transform(self, df):
        """Fit and transform"""
        self.is_fitted = True
        return self._create_features(df, fit=True)
    
    def transform(self, df):
        """Transform"""
        if not self.is_fitted:
            raise ValueError("Must fit first!")
        return self._create_features(df, fit=False)
    
    def _create_features(self, df, fit=False):
        """Create features"""
        df = df.copy()
        
        # Time features
        df['hour'] = df['date'].dt.hour
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
        
        # Amount features
        df['log_amount'] = np.log1p(df['amount'])
        df['amount_squared'] = df['amount'] ** 2
        
        # Velocity features (simplified)
        df['user_txn_count'] = df.groupby('user_id').cumcount()
        
        # Behavioral
        df['is_high_amount'] = (df['amount'] > df['amount'].quantile(0.95)).astype(int)
        
        feature_cols = [
            'amount', 'hour', 'day_of_week', 'is_weekend', 'is_international',
            'is_night', 'log_amount', 'amount_squared', 'user_txn_count', 'is_high_amount'
        ]
        
        X = df[feature_cols].copy()
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return pd.DataFrame(X_scaled, columns=feature_cols, index=df.index)
