"""
Fraud Detection - Training Script
Ejecutar: python src/train.py
"""
from data import generate_fraud_data, temporal_split
from features import FraudFeatureEngineer
from model import FraudDetectionModel
import json
from pathlib import Path

def main():
    print("=" * 60)
    print("🚨 FRAUD DETECTION - TRAINING")
    print("=" * 60)
    
    # 1. Generate data
    print("\n1️⃣  Generating data...")
    df = generate_fraud_data(10000)
    print(f"   ✅ {df.shape[0]} transactions | Fraud: {df['fraud'].mean():.2%}")
    
    # 2. Temporal split
    print("\n2️⃣  Splitting data...")
    train, val, test = temporal_split(df)
    print(f"   ✅ Train: {train.shape[0]} | Val: {val.shape[0]} | Test: {test.shape[0]}")
    
    # 3. Features
    print("\n3️⃣  Engineering features...")
    engineer = FraudFeatureEngineer()
    X_train = engineer.fit_transform(train)
    X_val = engineer.transform(val)
    X_test = engineer.transform(test)
    print(f"   ✅ {X_train.shape[1]} features")
    
    # 4. Train
    print("\n4️⃣  Training model...")
    model = FraudDetectionModel()
    model.train(X_train, train['fraud'].values)
    
    # 5. Optimize threshold
    print("\n5️⃣  Optimizing threshold...")
    model.optimize_threshold(X_val, val['fraud'].values, cost_fn=500, cost_fp=10)
    
    # 6. Evaluate
    print("\n6️⃣  Evaluating...")
    train_metrics, _ = model.evaluate(X_train, train['fraud'].values, 'train')
    val_metrics, _ = model.evaluate(X_val, val['fraud'].values, 'validation')
    test_metrics, _ = model.evaluate(X_test, test['fraud'].values, 'test')
    
    # 7. Results
    print("\n" + "=" * 60)
    print("📊 RESULTS")
    print("=" * 60)
    
    for metrics in [train_metrics, val_metrics, test_metrics]:
        print(f"\n{metrics['set'].upper()}:")
        print(f"  ROC-AUC: {metrics['roc_auc']:.3f}")
        print(f"  PR-AUC:  {metrics['pr_auc']:.3f}")
        print(f"  FPR:     {metrics['fpr']:.3f}")
        print(f"  TPR:     {metrics['tpr']:.3f}")
    
    # 8. Save
    print("\n" + "=" * 60)
    results = {
        'train': train_metrics,
        'validation': val_metrics,
        'test': test_metrics,
        'threshold': float(model.threshold)
    }
    
    # Try to save in reports folder, fallback to temp
    saved = False
    try:
        report_dir = Path(__file__).parent.parent / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        output_file = report_dir / "metrics.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"✅ Results saved to {output_file}")
        saved = True
    except (PermissionError, OSError) as e:
        print(f"⚠️  Could not save to reports folder: {e}")
    
    if not saved:
        try:
            import tempfile
            temp_dir = Path(tempfile.gettempdir()) / "fintech-portfolio" / "fraud-detection"
            temp_dir.mkdir(parents=True, exist_ok=True)
            output_file = temp_dir / "metrics.json"
            with open(output_file, "w") as f:
                json.dump(results, f, indent=2)
            print(f"✅ Results saved to {output_file}")
        except Exception as e:
            print(f"⚠️  Could not save results: {e}")
    
    print("\n🎉 Done!")

if __name__ == "__main__":
    main()
