"""
Fraud Detection - Model Module
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, precision_recall_curve, auc

class FraudDetectionModel:
    """Fraud detection model"""
    
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.threshold = 0.5
    
    def train(self, X, y):
        """Train model"""
        self.model.fit(X, y)
        print(f"✅ Model trained")
    
    def predict_proba(self, X):
        """Predict probabilities"""
        return self.model.predict_proba(X)[:, 1]
    
    def evaluate(self, X, y, set_name='test'):
        """Evaluate model"""
        y_pred_proba = self.predict_proba(X)
        y_pred = (y_pred_proba >= self.threshold).astype(int)
        
        roc_auc = roc_auc_score(y, y_pred_proba)
        
        # PR-AUC
        precision, recall, _ = precision_recall_curve(y, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        
        metrics = {
            'set': set_name,
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc),
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'fpr': float(fp / (fp + tn)) if (fp + tn) > 0 else 0,
            'tpr': float(tp / (tp + fn)) if (tp + fn) > 0 else 0,
        }
        
        return metrics, y_pred_proba
    
    def optimize_threshold(self, X, y, cost_fn=500, cost_fp=10):
        """Optimize threshold by cost"""
        y_pred_proba = self.predict_proba(X)
        thresholds = np.linspace(0, 1, 100)
        
        best_profit = -np.inf
        best_threshold = 0.5
        
        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
            profit = tp * 1 - fn * cost_fn - fp * cost_fp
            
            if profit > best_profit:
                best_profit = profit
                best_threshold = threshold
        
        self.threshold = best_threshold
        print(f"✅ Optimal threshold: {best_threshold:.3f}")
        return best_threshold, best_profit
