import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

# Generate synthetic insurance fraud detection dataset
def generate_insurance_fraud_dataset(n_samples=10000):
    """Generate synthetic insurance fraud dataset with realistic features"""
    
    data = {}
    
    # Basic IDs
    data['policy_id'] = [f'POL_{str(i).zfill(6)}' for i in range(1, n_samples + 1)]
    data['customer_id'] = [f'CUST_{str(i).zfill(6)}' for i in range(1, n_samples + 1)]
    
    # Policy details
    policy_types = ['Auto', 'Home', 'Health', 'Life', 'Travel']
    data['policy_type'] = np.random.choice(policy_types, n_samples, p=[0.4, 0.25, 0.2, 0.1, 0.05])
    
    data['premium_amount'] = np.random.gamma(2, 500)  # Gamma distribution for realistic premiums
    
    # Policy issue dates (last 2 years)
    start_date = datetime.now() - timedelta(days=730)
    data['policy_issue_date'] = [start_date + timedelta(days=np.random.randint(0, 730)) for _ in range(n_samples)]
    
    # Claim details
    data['claim_amount'] = np.random.gamma(1.5, 800)  # Claims tend to be higher than premiums
    
    # Claim dates (after policy issue)
    data['claim_date'] = []
    for i, issue_date in enumerate(data['policy_issue_date']):
        days_after_issue = np.random.randint(1, min(365, (datetime.now() - issue_date).days + 1))
        data['claim_date'].append(issue_date + timedelta(days=days_after_issue))
    
    # Time since policy issue (important fraud indicator)
    data['days_since_policy_issue'] = [(claim_date - issue_date).days 
                                      for claim_date, issue_date in 
                                      zip(data['claim_date'], data['policy_issue_date'])]
    
    # Customer demographics
    data['customer_age'] = np.random.randint(18, 80, n_samples)
    regions = ['North', 'South', 'East', 'West', 'Central']
    data['customer_region'] = np.random.choice(regions, n_samples)
    
    income_groups = ['Low', 'Medium', 'High']
    data['income_group'] = np.random.choice(income_groups, n_samples, p=[0.3, 0.5, 0.2])
    
    # Claim frequency (number of previous claims)
    data['previous_claims'] = np.random.poisson(0.8, n_samples)  # Most customers have few claims
    
    # Accident descriptions (text field for NLP)
    accident_descriptions = [
        "Minor fender bender at intersection",
        "Rear-ended at traffic light",
        "Hit and run in parking lot",
        "Collision with deer on highway",
        "Fire damage to property",
        "Theft of personal belongings",
        "Water damage from burst pipe",
        "Slip and fall accident",
        "Medical emergency treatment",
        "Vandalism to vehicle",
        "Storm damage to roof",
        "Breaking and entering",
        "Equipment malfunction",
        "Personal injury from accident"
    ]
    
    fraudulent_descriptions = [
        "Staged accident at roundabout",
        "Exaggerated injury claims",
        "False theft report",
        "Inflated damage estimates",
        "Pre-existing damage claimed as new",
        "Fake medical treatments",
        "Ghost accident claims"
    ]
    
    # Generate target variable first to influence other features
    fraud_rate = 0.08  # 8% fraud rate (realistic but detectable)
    n_fraud = int(n_samples * fraud_rate)
    fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)
    data['is_fraud'] = np.zeros(n_samples)
    data['is_fraud'][fraud_indices] = 1
    
    # Generate accident descriptions based on fraud status
    data['accident_description'] = []
    for i in range(n_samples):
        if data['is_fraud'][i] == 1:
            # Fraudulent claims have different language patterns
            if np.random.random() < 0.7:  # 70% chance of using fraudulent language
                desc = np.random.choice(fraudulent_descriptions)
            else:
                desc = np.random.choice(accident_descriptions)
        else:
            desc = np.random.choice(accident_descriptions)
        data['accident_description'].append(desc)
    
    # Create fraud-indicating features
    for i in range(n_samples):
        if data['is_fraud'][i] == 1:
            # Fraudulent claims tend to have certain characteristics
            
            # Higher claim amounts relative to premium
            if np.random.random() < 0.6:
                data['claim_amount'][i] *= np.random.uniform(2.0, 5.0)
            
            # Claims soon after policy issue (hit and run fraud)
            if np.random.random() < 0.4:
                data['days_since_policy_issue'][i] = np.random.randint(1, 30)
            
            # Higher frequency of previous claims
            if np.random.random() < 0.5:
                data['previous_claims'][i] = np.random.randint(3, 10)
    
    # Derived features
    data['claim_to_premium_ratio'] = data['claim_amount'] / data['premium_amount']
    
    # Binary features
    data['claim_weekend'] = [1 if date.weekday() >= 5 else 0 for date in data['claim_date']]
    data['high_risk_region'] = [1 if region in ['East', 'Central'] else 0 for region in data['customer_region']]
    data['young_driver'] = [1 if age < 25 else 0 for age in data['customer_age']]
    data['senior_driver'] = [1 if age > 65 else 0 for age in data['customer_age']]
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Round numerical columns
    df['premium_amount'] = df['premium_amount'].round(2)
    df['claim_amount'] = df['claim_amount'].round(2)
    df['claim_to_premium_ratio'] = df['claim_to_premium_ratio'].round(3)
    
    return df

# Generate the dataset
print("🔄 Generating synthetic insurance fraud dataset...")
df = generate_insurance_fraud_dataset(10000)

# Display basic information
print(f"✅ Dataset generated successfully!")
print(f"📊 Dataset shape: {df.shape}")
print(f"🎯 Fraud rate: {df['is_fraud'].mean():.2%}")
print(f"\n📋 Dataset columns:")
for i, col in enumerate(df.columns, 1):
    print(f"{i:2d}. {col}")

# Display first few rows
print("\n📊 First 5 rows of the dataset:")
df.head()