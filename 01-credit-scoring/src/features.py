"""
Credit Scoring - Features Module
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

class CreditFeatureEngineer:
    """Feature engineering for credit scoring"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.is_fitted = False
    
    def fit_transform(self, df):
        """Fit and transform"""
        self.is_fitted = True
        return self._create_features(df, fit=True)
    
    def transform(self, df):
        """Transform with fitted encoders"""
        if not self.is_fitted:
            raise ValueError("Must fit first!")
        return self._create_features(df, fit=False)
    
    def _create_features(self, df, fit=False):
        """Create features"""
        df = df.copy()
        
        # Numeric features
        df['age_group'] = pd.cut(df['age'], bins=[0, 25, 35, 45, 55, 100], labels=[1,2,3,4,5]).astype(int)
        df['credit_to_income'] = df['credit_amount'] / (df['age'] * 1000)
        df['log_credit'] = np.log1p(df['credit_amount'])
        
        # Categorical features
        categorical_cols = ['purpose', 'checking_status']
        
        for col in categorical_cols:
            if fit:
                le = LabelEncoder()
                df[f'{col}_enc'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                df[f'{col}_enc'] = self.label_encoders[col].transform(df[col].astype(str))
        
        # Derived features
        df['credit_duration'] = df['credit_amount'] * df['duration']
        df['age_credit'] = df['age'] / (df['credit_amount'] / 1000)
        
        feature_cols = [
            'age', 'credit_amount', 'duration', 'num_credits', 'employment_years',
            'age_group', 'credit_to_income', 'log_credit',
            'purpose_enc', 'checking_status_enc',
            'credit_duration', 'age_credit'
        ]
        
        X = df[feature_cols].copy()
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return pd.DataFrame(X_scaled, columns=feature_cols, index=df.index)
