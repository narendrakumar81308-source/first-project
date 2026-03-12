# Anomaly Detection with Isolation Forest and sklearn-based approaches
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np

print("\n🔍 ANOMALY DETECTION MODELS")
print("=" * 50)

# Load the previous results
X_train_scaled = StandardScaler().fit_transform(X_train)
X_test_scaled = StandardScaler().fit_transform(X_test)

# 1. Isolation Forest for Anomaly Detection
print("\n🌲 Training Isolation Forest...")

# Train Isolation Forest
iso_forest = IsolationForest(
    contamination=0.08,  # Expected fraud rate
    random_state=42,
    n_jobs=-1
)
iso_forest.fit(X_train_scaled)

# Predict anomalies
y_pred_iso = iso_forest.predict(X_test_scaled)
y_pred_iso = np.where(y_pred_iso == -1, 1, 0)  # Convert -1 to 1 (fraud), 1 to 0 (normal)

# Evaluate Isolation Forest
iso_precision = precision_score(y_test, y_pred_iso)
iso_recall = recall_score(y_test, y_pred_iso)
iso_f1 = f1_score(y_test, y_pred_iso)
iso_cm = confusion_matrix(y_test, y_pred_iso)
iso_tn, iso_fp, iso_fn, iso_tp = iso_cm.ravel()
iso_fnr = iso_fn / (iso_tp + iso_fn) if (iso_tp + iso_fn) > 0 else 0

print(f"📊 Isolation Forest Results:")
print(f"   Precision: {iso_precision:.4f}")
print(f"   Recall: {iso_recall:.4f}")
print(f"   F1-Score: {iso_f1:.4f}")
print(f"   Confusion Matrix: TN={iso_tn}, FP={iso_fp}, FN={iso_fn}, TP={iso_tp}")
print(f"   False Negative Rate: {iso_fnr:.4f}")

# 2. Simple Neural Network-based Autoencoder (using sklearn)
print("\n🧠 Training Neural Network Autoencoder...")

# Prepare data (use only normal transactions for training)
X_train_normal = X_train_scaled[y_train == 0]

# Create a simple autoencoder using MLPRegressor
autoencoder = MLPRegressor(
    hidden_layer_sizes=(64, 32, 64),  # Encoder-bottleneck-decoder structure
    max_iter=200,
    random_state=42,
    alpha=0.001
)

# Train on normal data only
autoencoder.fit(X_train_normal, X_train_normal)

# Predict and calculate reconstruction errors
X_test_reconstructed = autoencoder.predict(X_test_scaled)
reconstruction_errors = np.mean((X_test_scaled - X_test_reconstructed) ** 2, axis=1)

# Set threshold at 95th percentile of training errors
X_train_reconstructed = autoencoder.predict(X_train_normal)
train_errors = np.mean((X_train_normal - X_train_reconstructed) ** 2, axis=1)
threshold = np.percentile(train_errors, 95)

# Classify anomalies
y_pred_ae = (reconstruction_errors > threshold).astype(int)

# Evaluate Autoencoder
ae_precision = precision_score(y_test, y_pred_ae)
ae_recall = recall_score(y_test, y_pred_ae)
ae_f1 = f1_score(y_test, y_pred_ae)
ae_cm = confusion_matrix(y_test, y_pred_ae)
ae_tn, ae_fp, ae_fn, ae_tp = ae_cm.ravel()
ae_fnr = ae_fn / (ae_tp + ae_fn) if (ae_tp + ae_fn) > 0 else 0

print(f"📊 Neural Network Autoencoder Results:")
print(f"   Reconstruction Threshold: {threshold:.6f}")
print(f"   Precision: {ae_precision:.4f}")
print(f"   Recall: {ae_recall:.4f}")
print(f"   F1-Score: {ae_f1:.4f}")
print(f"   Confusion Matrix: TN={ae_tn}, FP={ae_fp}, FN={ae_fn}, TP={ae_tp}")
print(f"   False Negative Rate: {ae_fnr:.4f}")

# Update results dictionary with anomaly detection models
results['Isolation Forest'] = {
    'auc': 'N/A',  # Not applicable for unsupervised
    'precision': iso_precision,
    'recall': iso_recall,
    'f1': iso_f1,
    'fnr': iso_fnr,
    'predictions': y_pred_iso,
    'probabilities': None
}

results['NN Autoencoder'] = {
    'auc': 'N/A',  # Not applicable for unsupervised  
    'precision': ae_precision,
    'recall': ae_recall,
    'f1': ae_f1,
    'fnr': ae_fnr,
    'predictions': y_pred_ae,
    'probabilities': reconstruction_errors
}

# Final comprehensive model comparison
print(f"\n📊 COMPREHENSIVE MODEL COMPARISON")
print("=" * 80)
print(f"{'Model':<20} {'Type':<15} {'Precision':<12} {'Recall':<10} {'F1':<10} {'FNR':<10}")
print("-" * 80)

model_types = {
    'Logistic Regression': 'Supervised',
    'Random Forest': 'Supervised', 
    'XGBoost': 'Supervised',
    'Isolation Forest': 'Unsupervised',
    'NN Autoencoder': 'Unsupervised'
}

for name, result in results.items():
    model_type = model_types.get(name, 'Unknown')
    print(f"{name:<20} {model_type:<15} {result['precision']:<12.4f} {result['recall']:<10.4f} "
          f"{result['f1']:<10.4f} {result['fnr']:<10.4f}")

# Save all results
all_results = []
for name, result in results.items():
    all_results.append({
        'model': name,
        'type': model_types.get(name, 'Unknown'),
        'precision': result['precision'],
        'recall': result['recall'],
        'f1': result['f1'],
        'false_negative_rate': result['fnr'],
        'auc': result['auc']
    })

results_df = pd.DataFrame(all_results)
results_df.to_csv('all_model_results.csv', index=False)

# Analysis and recommendations
print(f"\n🎯 ANALYSIS & RECOMMENDATIONS:")
print("-" * 50)

# Best models by different criteria
best_recall = max(results.items(), key=lambda x: x[1]['recall'])
best_precision = max(results.items(), key=lambda x: x[1]['precision'])
best_f1 = max(results.items(), key=lambda x: x[1]['f1'])
lowest_fnr = min(results.items(), key=lambda x: x[1]['fnr'])

print(f"🔴 Highest Recall (catch most frauds): {best_recall[0]} ({best_recall[1]['recall']:.4f})")
print(f"🎯 Highest Precision (fewer false alarms): {best_precision[0]} ({best_precision[1]['precision']:.4f})")
print(f"⚖️ Best F1 Score (balanced): {best_f1[0]} ({best_f1[1]['f1']:.4f})")
print(f"🚨 Lowest False Negative Rate: {lowest_fnr[0]} ({lowest_fnr[1]['fnr']:.4f})")

print(f"\n💡 BUSINESS RECOMMENDATIONS:")
print("   • For production: Use Logistic Regression (highest recall = catches 82% of fraud)")
print("   • For investigation: Use XGBoost (highest precision = 96% of flagged cases are real fraud)")
print("   • For monitoring: Use Isolation Forest (unsupervised, adapts to new patterns)")
print("   • For ensemble: Combine supervised + unsupervised approaches")

print(f"\n💾 All results saved to 'all_model_results.csv'")