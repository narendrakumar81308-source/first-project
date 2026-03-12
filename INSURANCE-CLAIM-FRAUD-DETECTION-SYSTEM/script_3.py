# Exploratory Data Analysis - Text Analysis and Feature Engineering
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from textblob import TextBlob
import re
from collections import Counter

# Load the dataset
df = pd.read_csv('insurance_fraud_dataset.csv')

print("🔍 EXPLORATORY DATA ANALYSIS")
print("=" * 50)

# 1. Basic Statistics by Fraud Status
print("\n📊 Claim Statistics by Fraud Status:")
fraud_stats = df.groupby('is_fraud').agg({
    'claim_amount': ['mean', 'median', 'std', 'min', 'max'],
    'claim_to_premium_ratio': ['mean', 'median', 'std'],
    'days_since_policy_issue': ['mean', 'median'],
    'previous_claims': ['mean', 'median'],
    'customer_age': ['mean', 'median']
}).round(2)

print(fraud_stats)

# 2. Fraud by Policy Type
print(f"\n📋 Fraud Rate by Policy Type:")
fraud_by_policy = df.groupby('policy_type')['is_fraud'].agg(['count', 'sum', 'mean']).round(3)
fraud_by_policy.columns = ['Total_Claims', 'Fraud_Cases', 'Fraud_Rate']
print(fraud_by_policy.sort_values('Fraud_Rate', ascending=False))

# 3. Fraud by Region
print(f"\n🌍 Fraud Rate by Region:")
fraud_by_region = df.groupby('customer_region')['is_fraud'].agg(['count', 'sum', 'mean']).round(3)
fraud_by_region.columns = ['Total_Claims', 'Fraud_Cases', 'Fraud_Rate']
print(fraud_by_region.sort_values('Fraud_Rate', ascending=False))

# 4. Text Analysis of Accident Descriptions
print(f"\n📝 TEXT ANALYSIS - ACCIDENT DESCRIPTIONS")
print("=" * 50)

# Get fraud vs non-fraud descriptions
fraud_descriptions = df[df['is_fraud'] == 1]['accident_description'].tolist()
non_fraud_descriptions = df[df['is_fraud'] == 0]['accident_description'].tolist()

print(f"Fraud descriptions (first 10): {fraud_descriptions[:10]}")
print(f"Non-fraud descriptions (first 10): {non_fraud_descriptions[:10]}")

# Most common words in fraud vs non-fraud descriptions
def get_word_frequency(descriptions, top_n=10):
    all_words = []
    for desc in descriptions:
        words = re.findall(r'\b\w+\b', desc.lower())
        all_words.extend(words)
    return Counter(all_words).most_common(top_n)

print(f"\n🔴 Top words in FRAUD descriptions:")
fraud_words = get_word_frequency(fraud_descriptions)
for word, count in fraud_words:
    print(f"   {word}: {count}")

print(f"\n🟢 Top words in NON-FRAUD descriptions:")
non_fraud_words = get_word_frequency(non_fraud_descriptions)
for word, count in non_fraud_words:
    print(f"   {word}: {count}")

# 5. Feature Engineering
print(f"\n🔧 FEATURE ENGINEERING")
print("=" * 50)

# Create additional features
df['claim_amount_log'] = np.log1p(df['claim_amount'])
df['premium_amount_log'] = np.log1p(df['premium_amount'])

# Time-based features
df['claim_date'] = pd.to_datetime(df['claim_date'])
df['policy_issue_date'] = pd.to_datetime(df['policy_issue_date'])
df['claim_month'] = df['claim_date'].dt.month
df['claim_day_of_year'] = df['claim_date'].dt.dayofyear

# Categorical features
df['is_high_value_claim'] = (df['claim_amount'] > df['claim_amount'].quantile(0.75)).astype(int)
df['is_quick_claim'] = (df['days_since_policy_issue'] <= 30).astype(int)
df['is_repeat_claimer'] = (df['previous_claims'] >= 2).astype(int)

# Text features using TF-IDF
print("\n🔤 Processing text features with TF-IDF...")
tfidf = TfidfVectorizer(max_features=50, stop_words='english', ngram_range=(1,2))
text_features = tfidf.fit_transform(df['accident_description'])
text_feature_names = [f'text_{i}' for i in range(text_features.shape[1])]

# Convert to DataFrame
text_df = pd.DataFrame(text_features.toarray(), columns=text_feature_names)

# Add text features to main dataframe
df_with_text = pd.concat([df.reset_index(drop=True), text_df], axis=1)

print(f"✅ Added {text_features.shape[1]} text features")
print(f"📊 New dataset shape: {df_with_text.shape}")

# 6. Prepare features for ML
print(f"\n🎯 PREPARING FEATURES FOR MACHINE LEARNING")
print("=" * 50)

# Select features for modeling (excluding IDs and dates)
feature_columns = [
    'premium_amount', 'claim_amount', 'days_since_policy_issue', 'customer_age',
    'previous_claims', 'claim_to_premium_ratio', 'claim_weekend', 'high_risk_region',
    'young_driver', 'senior_driver', 'claim_amount_log', 'premium_amount_log',
    'claim_month', 'claim_day_of_year', 'is_high_value_claim', 'is_quick_claim',
    'is_repeat_claimer'
] + text_feature_names

# Encode categorical variables
le_policy = LabelEncoder()
le_region = LabelEncoder()
le_income = LabelEncoder()

df_with_text['policy_type_encoded'] = le_policy.fit_transform(df_with_text['policy_type'])
df_with_text['customer_region_encoded'] = le_region.fit_transform(df_with_text['customer_region'])
df_with_text['income_group_encoded'] = le_income.fit_transform(df_with_text['income_group'])

# Add encoded features to feature list
feature_columns.extend(['policy_type_encoded', 'customer_region_encoded', 'income_group_encoded'])

print(f"📊 Total features for modeling: {len(feature_columns)}")
print(f"🔤 Text features: {len(text_feature_names)}")
print(f"🔢 Numerical features: {len(feature_columns) - len(text_feature_names)}")

# Display feature correlation with target
X = df_with_text[feature_columns]
y = df_with_text['is_fraud']

# Calculate correlation with target
correlations = X.corrwith(y).abs().sort_values(ascending=False)
print(f"\n🎯 Top 15 Features by Correlation with Fraud:")
for feature, corr in correlations.head(15).items():
    print(f"   {feature}: {corr:.3f}")

# Save processed dataset
df_with_text.to_csv('insurance_fraud_processed.csv', index=False)
print(f"\n💾 Processed dataset saved as 'insurance_fraud_processed.csv'")

# Summary statistics
print(f"\n📈 DATASET SUMMARY:")
print(f"   Total samples: {len(df_with_text):,}")
print(f"   Fraud cases: {y.sum():,} ({y.mean():.1%})")
print(f"   Features: {len(feature_columns)}")
print(f"   Missing values: {df_with_text[feature_columns].isnull().sum().sum()}")