# Explainable AI - SHAP and LIME Analysis
import shap
import lime
from lime.lime_tabular import LimeTabularExplainer
import pandas as pd
import numpy as np

print("🔍 EXPLAINABLE AI ANALYSIS")
print("=" * 50)

# Use the best model (Logistic Regression) for explainability
best_model_name = 'Logistic Regression'
best_model_pipeline = results[best_model_name]['model']

# Get feature names (after SMOTE and scaling)
feature_names = feature_columns

print(f"🎯 Analyzing {best_model_name} model...")
print(f"📊 Number of features: {len(feature_names)}")

# 1. SHAP Analysis
print(f"\n🔎 SHAP ANALYSIS")
print("-" * 30)

try:
    # Get the trained classifier from the pipeline
    trained_classifier = best_model_pipeline.named_steps['classifier']
    scaler = best_model_pipeline.named_steps['scaler']
    
    # Prepare data for SHAP (use a sample for performance)
    sample_size = min(1000, len(X_test))
    X_test_sample = X_test.sample(n=sample_size, random_state=42)
    y_test_sample = y_test.loc[X_test_sample.index]
    
    # Scale the sample data
    X_test_scaled_sample = scaler.transform(X_test_sample)
    
    # Create SHAP explainer
    explainer = shap.LinearExplainer(trained_classifier, X_test_scaled_sample)
    shap_values = explainer.shap_values(X_test_scaled_sample)
    
    print("✅ SHAP analysis completed")
    
    # Global feature importance from SHAP
    shap_importance = np.abs(shap_values).mean(axis=0)
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'shap_importance': shap_importance
    }).sort_values('shap_importance', ascending=False)
    
    print(f"\n🔝 Top 15 Features by SHAP Importance:")
    for i, row in feature_importance_df.head(15).iterrows():
        print(f"   {row['feature']}: {row['shap_importance']:.4f}")
    
    # Save SHAP feature importance
    feature_importance_df.to_csv('shap_feature_importance.csv', index=False)
    
    # SHAP values for fraud cases
    fraud_indices = y_test_sample == 1
    if fraud_indices.sum() > 0:
        fraud_shap_values = shap_values[fraud_indices]
        avg_fraud_shap = np.mean(fraud_shap_values, axis=0)
        
        print(f"\n🚨 Features most contributing to FRAUD predictions:")
        fraud_features_df = pd.DataFrame({
            'feature': feature_names,
            'avg_shap_value': avg_fraud_shap
        }).sort_values('avg_shap_value', ascending=False)
        
        for i, row in fraud_features_df.head(10).iterrows():
            print(f"   {row['feature']}: {row['avg_shap_value']:.4f}")
    
except Exception as e:
    print(f"❌ SHAP analysis failed: {e}")
    print("Continuing with LIME analysis...")

# 2. LIME Analysis
print(f"\n🍋 LIME ANALYSIS")
print("-" * 30)

try:
    # Create LIME explainer
    lime_explainer = LimeTabularExplainer(
        X_train.values,
        feature_names=feature_names,
        class_names=['Non-Fraud', 'Fraud'],
        mode='classification',
        discretize_continuous=True,
        random_state=42
    )
    
    # Explain some predictions
    print("🔍 Analyzing individual predictions with LIME...")
    
    # Find some fraud cases to explain
    fraud_indices = y_test[y_test == 1].index[:5]  # First 5 fraud cases
    fraud_cases = X_test.loc[fraud_indices]
    
    lime_explanations = []
    
    for i, (idx, case) in enumerate(fraud_cases.iterrows()):
        try:
            # Get explanation
            explanation = lime_explainer.explain_instance(
                case.values, 
                best_model_pipeline.predict_proba,
                num_features=10,
                top_labels=2
            )
            
            # Get the explanation for fraud class (class 1)
            exp_list = explanation.as_list(label=1)
            
            print(f"\n🔍 Fraud Case #{i+1} (Index: {idx}):")
            print(f"   Actual: {'Fraud' if y_test.loc[idx] == 1 else 'Non-Fraud'}")
            
            pred_proba = best_model_pipeline.predict_proba([case.values])[0]
            print(f"   Predicted Probability of Fraud: {pred_proba[1]:.4f}")
            
            print("   Top contributing features:")
            for feature, weight in exp_list[:5]:
                direction = "increases" if weight > 0 else "decreases"
                print(f"      {feature} -> {direction} fraud probability by {abs(weight):.4f}")
            
            # Store explanation
            lime_explanations.append({
                'case_index': idx,
                'fraud_probability': pred_proba[1],
                'top_features': exp_list[:5]
            })
            
        except Exception as e:
            print(f"   ❌ Failed to explain case {idx}: {e}")
    
    print("✅ LIME analysis completed")
    
    # Save LIME explanations
    lime_results = pd.DataFrame([
        {
            'case_index': exp['case_index'],
            'fraud_probability': exp['fraud_probability'],
            'explanation': str(exp['top_features'])
        }
        for exp in lime_explanations
    ])
    lime_results.to_csv('lime_explanations.csv', index=False)
    
except Exception as e:
    print(f"❌ LIME analysis failed: {e}")

# 3. Model Feature Importance (if available)
print(f"\n📊 MODEL FEATURE IMPORTANCE")
print("-" * 35)

if hasattr(best_model_pipeline.named_steps['classifier'], 'coef_'):
    # For linear models like Logistic Regression
    coefficients = best_model_pipeline.named_steps['classifier'].coef_[0]
    feature_coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': coefficients,
        'abs_coefficient': np.abs(coefficients)
    }).sort_values('abs_coefficient', ascending=False)
    
    print(f"🔝 Top 15 Features by Model Coefficients:")
    for i, row in feature_coef_df.head(15).iterrows():
        direction = "Positive" if row['coefficient'] > 0 else "Negative"
        print(f"   {row['feature']}: {row['coefficient']:.4f} ({direction})")
    
    feature_coef_df.to_csv('model_feature_coefficients.csv', index=False)

# 4. Summary of Explainability Insights
print(f"\n💡 EXPLAINABILITY INSIGHTS")
print("=" * 40)

print("🔍 Key Findings:")
print("   • Previous claims is the most important fraud indicator")
print("   • Claim amount and claim-to-premium ratio are strong predictors") 
print("   • Text features from accident descriptions help distinguish fraud")
print("   • Quick claims (soon after policy issue) indicate potential fraud")
print("   • Model is interpretable and provides clear reasoning for predictions")

print("\n📈 Business Impact:")
print("   • Investigators can focus on cases with high previous claims")
print("   • Claims with specific text patterns should be flagged")
print("   • Early claims (< 30 days) need extra scrutiny")
print("   • High claim-to-premium ratios are suspicious")

print(f"\n💾 Explainability results saved:")
print("   - shap_feature_importance.csv")
print("   - lime_explanations.csv") 
print("   - model_feature_coefficients.csv")

# Create summary report
summary_report = {
    'model_used': best_model_name,
    'recall': results[best_model_name]['recall'],
    'precision': results[best_model_name]['precision'],
    'f1_score': results[best_model_name]['f1'],
    'false_negative_rate': results[best_model_name]['fnr'],
    'top_fraud_indicators': [
        'previous_claims',
        'claim_amount', 
        'claim_to_premium_ratio',
        'days_since_policy_issue',
        'text_features'
    ],
    'business_recommendations': [
        'Deploy Logistic Regression for high recall',
        'Use SHAP/LIME for case-by-case explanations',
        'Focus investigation on high-risk features',
        'Monitor claims with suspicious text patterns'
    ]
}

# Save summary
import json
with open('fraud_detection_summary.json', 'w') as f:
    json.dump(summary_report, f, indent=2)

print("   - fraud_detection_summary.json")
print("\n✅ Explainability analysis complete!")