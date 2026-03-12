# Machine Learning Models for Insurance Fraud Detection
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings('ignore')

# Load processed data
df = pd.read_csv('insurance_fraud_processed.csv')

print("🤖 MACHINE LEARNING MODELS FOR FRAUD DETECTION")
print("=" * 60)

# Prepare features and target
feature_columns = [col for col in df.columns if col not in [
    'policy_id', 'customer_id', 'policy_issue_date', 'claim_date', 
    'accident_description', 'policy_type', 'customer_region', 
    'income_group', 'is_fraud'
]]

X = df[feature_columns]
y = df['is_fraud']

print(f"📊 Features selected: {len(feature_columns)}")
print(f"🎯 Class distribution: Fraud={y.sum()}, Non-fraud={len(y)-y.sum()}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"🔄 Train set: {X_train.shape[0]} samples")
print(f"🧪 Test set: {X_test.shape[0]} samples")

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=-1)
}

# Model evaluation function
def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Comprehensive model evaluation"""
    print(f"\n🔍 Evaluating {model_name}...")
    
    # Create pipeline with SMOTE for handling class imbalance
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('classifier', model)
    ])
    
    # Fit the model
    pipeline.fit(X_train, y_train)
    
    # Predictions
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # Metrics
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    print(f"📊 {model_name} Results:")
    print(f"   AUC Score: {auc_score:.4f}")
    print("\n   Classification Report:")
    report = classification_report(y_test, y_pred, output_dict=True)
    print(f"      Precision (Fraud): {report['1']['precision']:.4f}")
    print(f"      Recall (Fraud): {report['1']['recall']:.4f}")
    print(f"      F1-Score (Fraud): {report['1']['f1-score']:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"   Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    # False negative rate (critical for fraud detection)
    fnr = fn / (tp + fn)
    print(f"   False Negative Rate: {fnr:.4f} (Lower is better)")
    
    return {
        'model': pipeline,
        'auc': auc_score,
        'precision': report['1']['precision'],
        'recall': report['1']['recall'],
        'f1': report['1']['f1-score'],
        'fnr': fnr,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

# Train and evaluate all models
results = {}
for name, model in models.items():
    results[name] = evaluate_model(model, X_train, X_test, y_train, y_test, name)

# Compare models
print(f"\n📊 MODEL COMPARISON SUMMARY")
print("=" * 60)
print(f"{'Model':<20} {'AUC':<8} {'Precision':<10} {'Recall':<8} {'F1':<8} {'FNR':<8}")
print("-" * 60)

for name, result in results.items():
    print(f"{name:<20} {result['auc']:<8.4f} {result['precision']:<10.4f} "
          f"{result['recall']:<8.4f} {result['f1']:<8.4f} {result['fnr']:<8.4f}")

# Find best model (prioritizing recall to minimize false negatives)
best_model = max(results.items(), key=lambda x: x[1]['recall'])
print(f"\n🏆 Best model (highest recall): {best_model[0]}")
print(f"   Recall: {best_model[1]['recall']:.4f}")
print(f"   AUC: {best_model[1]['auc']:.4f}")

# Feature importance for best model
best_pipeline = best_model[1]['model']
if hasattr(best_pipeline.named_steps['classifier'], 'feature_importances_'):
    feature_importance = best_pipeline.named_steps['classifier'].feature_importances_
    feature_names = feature_columns
    
    # Top 15 most important features
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print(f"\n🔝 Top 15 Most Important Features ({best_model[0]}):")
    for i, row in importance_df.head(15).iterrows():
        print(f"   {row['feature']}: {row['importance']:.4f}")

print(f"\n💾 Saving model results...")

# Save model results
model_results = pd.DataFrame([
    {
        'model': name,
        'auc': result['auc'],
        'precision': result['precision'],
        'recall': result['recall'],
        'f1': result['f1'],
        'false_negative_rate': result['fnr']
    }
    for name, result in results.items()
])

model_results.to_csv('model_results.csv', index=False)
print("✅ Model results saved to 'model_results.csv'")

# Save the best model predictions for explainability analysis
best_predictions = pd.DataFrame({
    'actual': y_test.values,
    'predicted': best_model[1]['predictions'],
    'probability': best_model[1]['probabilities']
})
best_predictions.to_csv('best_model_predictions.csv', index=False)
print("✅ Best model predictions saved to 'best_model_predictions.csv'")