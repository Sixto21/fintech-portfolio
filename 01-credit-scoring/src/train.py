"""
Credit Scoring - Training Script
Ejecutar: python src/train.py
"""
from data import load_german_credit, temporal_split
from features import CreditFeatureEngineer
from model import CreditScoringModel
import json
from pathlib import Path

def main():
    print("=" * 60)
    print("🏦 CREDIT SCORING - TRAINING")
    print("=" * 60)
    
    # 1. Load data
    print("\n1️⃣  Loading data...")
    df = load_german_credit()
    print(f"   ✅ {df.shape[0]} records | Default: {df['default'].mean():.2%}")
    
    # 2. Temporal split
    print("\n2️⃣  Splitting data...")
    train, val, test = temporal_split(df)
    print(f"   ✅ Train: {train.shape[0]} | Val: {val.shape[0]} | Test: {test.shape[0]}")
    
    # 3. Feature engineering
    print("\n3️⃣  Engineering features...")
    engineer = CreditFeatureEngineer()
    X_train = engineer.fit_transform(train)
    X_val = engineer.transform(val)
    X_test = engineer.transform(test)
    print(f"   ✅ {X_train.shape[1]} features")
    
    # 4. Train model
    print("\n4️⃣  Training model...")
    model = CreditScoringModel()
    model.train(X_train, train['default'].values)
    
    # 5. Optimize threshold
    print("\n5️⃣  Optimizing threshold...")
    model.optimize_threshold(X_val, val['default'].values, cost_fn=5000, cost_fp=200)
    
    # 6. Evaluate
    print("\n6️⃣  Evaluating...")
    train_metrics, _ = model.evaluate(X_train, train['default'].values, 'train')
    val_metrics, _ = model.evaluate(X_val, val['default'].values, 'validation')
    test_metrics, _ = model.evaluate(X_test, test['default'].values, 'test')
    
    # 7. Results
    print("\n" + "=" * 60)
    print("📊 RESULTS")
    print("=" * 60)
    
    for metrics in [train_metrics, val_metrics, test_metrics]:
        print(f"\n{metrics['set'].upper()}:")
        print(f"  AUC:         {metrics['auc']:.3f}")
        print(f"  Sensitivity: {metrics['sensitivity']:.3f}")
        print(f"  Specificity: {metrics['specificity']:.3f}")
        print(f"  Precision:   {metrics['precision']:.3f}")
    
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
            temp_dir = Path(tempfile.gettempdir()) / "fintech-portfolio" / "credit-scoring"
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
