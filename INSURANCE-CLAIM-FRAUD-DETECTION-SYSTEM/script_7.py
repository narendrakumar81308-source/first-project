# Add Isolation Forest and Autoencoder for Anomaly Detection
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

print("\n🔍 ANOMALY DETECTION MODELS")
print("=" * 50)

# 1. Isolation Forest for Anomaly Detection
print("\n🌲 Training Isolation Forest...")

# Scale features for isolation forest
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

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
from sklearn.metrics import precision_score, recall_score, f1_score

iso_precision = precision_score(y_test, y_pred_iso)
iso_recall = recall_score(y_test, y_pred_iso)
iso_f1 = f1_score(y_test, y_pred_iso)
iso_cm = confusion_matrix(y_test, y_pred_iso)
iso_tn, iso_fp, iso_fn, iso_tp = iso_cm.ravel()
iso_fnr = iso_fn / (iso_tp + iso_fn)

print(f"📊 Isolation Forest Results:")
print(f"   Precision: {iso_precision:.4f}")
print(f"   Recall: {iso_recall:.4f}")
print(f"   F1-Score: {iso_f1:.4f}")
print(f"   Confusion Matrix: TN={iso_tn}, FP={iso_fp}, FN={iso_fn}, TP={iso_tp}")
print(f"   False Negative Rate: {iso_fnr:.4f}")

# 2. Autoencoder for Anomaly Detection
print("\n🧠 Training Autoencoder...")

# Prepare data for autoencoder (use only normal transactions for training)
X_train_normal = X_train_scaled[y_train == 0]  # Only non-fraud for training autoencoder
X_test_ae = X_test_scaled

# Define autoencoder architecture
input_dim = X_train_scaled.shape[1]
encoding_dim = 32  # Compressed representation

# Encoder
input_layer = Input(shape=(input_dim,))
encoded = Dense(64, activation='relu')(input_layer)
encoded = Dense(encoding_dim, activation='relu')(encoded)

# Decoder
decoded = Dense(64, activation='relu')(encoded)
decoded = Dense(input_dim, activation='linear')(decoded)

# Autoencoder model
autoencoder = Model(input_layer, decoded)
autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

# Train autoencoder
print("   Training autoencoder on normal transactions...")
history = autoencoder.fit(
    X_train_normal, X_train_normal,
    epochs=50,
    batch_size=256,
    validation_split=0.1,
    verbose=0
)

# Calculate reconstruction errors
X_test_pred = autoencoder.predict(X_test_ae, verbose=0)
reconstruction_errors = np.mean(np.square(X_test_ae - X_test_pred), axis=1)

# Determine threshold (95th percentile of training reconstruction errors)
X_train_pred = autoencoder.predict(X_train_normal, verbose=0)
train_reconstruction_errors = np.mean(np.square(X_train_normal - X_train_pred), axis=1)
threshold = np.percentile(train_reconstruction_errors, 95)

# Classify based on reconstruction error
y_pred_ae = (reconstruction_errors > threshold).astype(int)

# Evaluate Autoencoder
ae_precision = precision_score(y_test, y_pred_ae)
ae_recall = recall_score(y_test, y_pred_ae)
ae_f1 = f1_score(y_test, y_pred_ae)
ae_cm = confusion_matrix(y_test, y_pred_ae)
ae_tn, ae_fp, ae_fn, ae_tp = ae_cm.ravel()
ae_fnr = ae_fn / (ae_tp + ae_fn)

print(f"📊 Autoencoder Results:")
print(f"   Reconstruction Threshold: {threshold:.4f}")
print(f"   Precision: {ae_precision:.4f}")
print(f"   Recall: {ae_recall:.4f}")
print(f"   F1-Score: {ae_f1:.4f}")
print(f"   Confusion Matrix: TN={ae_tn}, FP={ae_fp}, FN={ae_fn}, TP={ae_tp}")
print(f"   False Negative Rate: {ae_fnr:.4f}")

# Update results dictionary
results['Isolation Forest'] = {
    'auc': 0.5,  # Not applicable for unsupervised
    'precision': iso_precision,
    'recall': iso_recall,
    'f1': iso_f1,
    'fnr': iso_fnr,
    'predictions': y_pred_iso,
    'probabilities': None
}

results['Autoencoder'] = {
    'auc': 0.5,  # Not applicable for unsupervised  
    'precision': ae_precision,
    'recall': ae_recall,
    'f1': ae_f1,
    'fnr': ae_fnr,
    'predictions': y_pred_ae,
    'probabilities': reconstruction_errors
}

# Updated model comparison
print(f"\n📊 COMPLETE MODEL COMPARISON")
print("=" * 70)
print(f"{'Model':<20} {'Precision':<12} {'Recall':<10} {'F1':<10} {'FNR':<10}")
print("-" * 70)

for name, result in results.items():
    print(f"{name:<20} {result['precision']:<12.4f} {result['recall']:<10.4f} "
          f"{result['f1']:<10.4f} {result['fnr']:<10.4f}")

# Save comprehensive results
comprehensive_results = pd.DataFrame([
    {
        'model': name,
        'precision': result['precision'],
        'recall': result['recall'],
        'f1': result['f1'],
        'false_negative_rate': result['fnr'],
        'auc': result['auc'] if result['auc'] != 0.5 else 'N/A'
    }
    for name, result in results.items()
])

comprehensive_results.to_csv('comprehensive_model_results.csv', index=False)
print("\n💾 Comprehensive results saved to 'comprehensive_model_results.csv'")

# Best overall model (considering both supervised and unsupervised)
print(f"\n🎖️ BEST PERFORMING MODELS:")
print(f"   Highest Recall (Supervised): {max(results.items(), key=lambda x: x[1]['recall'] if x[1]['auc'] > 0.5 else 0)[0]}")
print(f"   Best Unsupervised: Isolation Forest (more interpretable than Autoencoder)")
print(f"   Best Overall F1: {max(results.items(), key=lambda x: x[1]['f1'])[0]}")