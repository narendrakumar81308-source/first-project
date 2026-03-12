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
    
    # Basic IDs
    policy_ids = [f'POL_{str(i).zfill(6)}' for i in range(1, n_samples + 1)]
    customer_ids = [f'CUST_{str(i).zfill(6)}' for i in range(1, n_samples + 1)]
    
    # Policy details
    policy_types = ['Auto', 'Home', 'Health', 'Life', 'Travel']
    policy_type = np.random.choice(policy_types, n_samples, p=[0.4, 0.25, 0.2, 0.1, 0.05])
    
    premium_amount = np.random.gamma(2, 500, n_samples)  # Added size parameter
    
    # Policy issue dates (last 2 years)
    start_date = datetime.now() - timedelta(days=730)
    policy_issue_dates = [start_date + timedelta(days=np.random.randint(0, 730)) for _ in range(n_samples)]
    
    # Claim details - initialize
    claim_amounts = np.random.gamma(1.5, 800, n_samples).tolist()  # Added size parameter and convert to list
    
    # Claim dates (after policy issue)
    claim_dates = []
    for i, issue_date in enumerate(policy_issue_dates):
        days_after_issue = np.random.randint(1, min(365, (datetime.now() - issue_date).days + 1))
        claim_dates.append(issue_date + timedelta(days=days_after_issue))
    
    # Time since policy issue (important fraud indicator)
    days_since_policy_issue = [(claim_date - issue_date).days 
                              for claim_date, issue_date in 
                              zip(claim_dates, policy_issue_dates)]
    
    # Customer demographics
    customer_ages = np.random.randint(18, 80, n_samples).tolist()
    regions = ['North', 'South', 'East', 'West', 'Central']
    customer_regions = np.random.choice(regions, n_samples).tolist()
    
    income_groups = ['Low', 'Medium', 'High']
    income_group = np.random.choice(income_groups, n_samples, p=[0.3, 0.5, 0.2]).tolist()
    
    # Claim frequency (number of previous claims)
    previous_claims = np.random.poisson(0.8, n_samples).tolist()
    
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
    is_fraud = np.zeros(n_samples)
    is_fraud[fraud_indices] = 1
    
    # Generate accident descriptions based on fraud status
    accident_desc_list = []
    for i in range(n_samples):
        if is_fraud[i] == 1:
            # Fraudulent claims have different language patterns
            if np.random.random() < 0.7:  # 70% chance of using fraudulent language
                desc = np.random.choice(fraudulent_descriptions)
            else:
                desc = np.random.choice(accident_descriptions)
        else:
            desc = np.random.choice(accident_descriptions)
        accident_desc_list.append(desc)
    
    # Modify features for fraudulent claims
    for i in range(n_samples):
        if is_fraud[i] == 1:
            # Fraudulent claims tend to have certain characteristics
            
            # Higher claim amounts relative to premium
            if np.random.random() < 0.6:
                claim_amounts[i] *= np.random.uniform(2.0, 5.0)
            
            # Claims soon after policy issue (hit and run fraud)
            if np.random.random() < 0.4:
                days_since_policy_issue[i] = np.random.randint(1, 30)
            
            # Higher frequency of previous claims
            if np.random.random() < 0.5:
                previous_claims[i] = np.random.randint(3, 10)
    
    # Derived features
    claim_to_premium_ratio = [claim / premium for claim, premium in zip(claim_amounts, premium_amount)]
    
    # Binary features
    claim_weekend = [1 if date.weekday() >= 5 else 0 for date in claim_dates]
    high_risk_region = [1 if region in ['East', 'Central'] else 0 for region in customer_regions]
    young_driver = [1 if age < 25 else 0 for age in customer_ages]
    senior_driver = [1 if age > 65 else 0 for age in customer_ages]
    
    # Create DataFrame
    data = {
        'policy_id': policy_ids,
        'customer_id': customer_ids,
        'policy_type': policy_type,
        'premium_amount': np.round(premium_amount, 2),
        'policy_issue_date': policy_issue_dates,
        'claim_date': claim_dates,
        'claim_amount': np.round(claim_amounts, 2),
        'days_since_policy_issue': days_since_policy_issue,
        'customer_age': customer_ages,
        'customer_region': customer_regions,
        'income_group': income_group,
        'previous_claims': previous_claims,
        'accident_description': accident_desc_list,
        'claim_to_premium_ratio': np.round(claim_to_premium_ratio, 3),
        'claim_weekend': claim_weekend,
        'high_risk_region': high_risk_region,
        'young_driver': young_driver,
        'senior_driver': senior_driver,
        'is_fraud': is_fraud.astype(int)
    }
    
    df = pd.DataFrame(data)
    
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
print(df.head())

# Save the dataset to CSV
df.to_csv('insurance_fraud_dataset.csv', index=False)
print("\n💾 Dataset saved as 'insurance_fraud_dataset.csv'")

# Basic statistics
print(f"\n📈 Basic statistics:")
print(f"📊 Dataset shape: {df.shape}")
print(f"🎯 Fraud cases: {df['is_fraud'].sum()}")
print(f"✅ Non-fraud cases: {(df['is_fraud'] == 0).sum()}")
print(f"📊 Missing values: {df.isnull().sum().sum()}")

# Check data types
print(f"\n📝 Data types:")
print(df.dtypes)