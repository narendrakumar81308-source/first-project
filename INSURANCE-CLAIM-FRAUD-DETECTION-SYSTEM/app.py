
import pandas as pd
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify, redirect, url_for
from datetime import datetime
import os

app = Flask(__name__)

# Load the trained model
model = joblib.load('fraud_detection_model.pkl')

# Feature names (must match training data)
feature_names = ['premium_amount', 'claim_amount', 'days_since_policy_issue', 'customer_age', 'previous_claims', 'claim_to_premium_ratio', 'claim_weekend', 'high_risk_region', 'young_driver', 'senior_driver', 'claim_amount_log', 'premium_amount_log', 'claim_month', 'claim_day_of_year', 'is_high_value_claim', 'is_quick_claim', 'is_repeat_claimer', 'text_0', 'text_1', 'text_2', 'text_3', 'text_4', 'text_5', 'text_6', 'text_7', 'text_8', 'text_9', 'text_10', 'text_11', 'text_12', 'text_13', 'text_14', 'text_15', 'text_16', 'text_17', 'text_18', 'text_19', 'text_20', 'text_21', 'text_22', 'text_23', 'text_24', 'text_25', 'text_26', 'text_27', 'text_28', 'text_29', 'text_30', 'text_31', 'text_32', 'text_33', 'text_34', 'text_35', 'text_36', 'text_37', 'text_38', 'text_39', 'text_40', 'text_41', 'text_42', 'text_43', 'text_44', 'text_45', 'text_46', 'text_47', 'text_48', 'text_49', 'policy_type_encoded', 'customer_region_encoded', 'income_group_encoded']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = request.form

        # Extract and process input features
        features = []

        # Numerical features
        premium_amount = float(data.get('premium_amount', 1000))
        claim_amount = float(data.get('claim_amount', 500))
        customer_age = int(data.get('customer_age', 35))
        previous_claims = int(data.get('previous_claims', 0))
        days_since_policy = int(data.get('days_since_policy', 30))

        # Calculate derived features
        claim_to_premium_ratio = claim_amount / premium_amount
        claim_amount_log = np.log1p(claim_amount)
        premium_amount_log = np.log1p(premium_amount)

        # Binary features
        claim_weekend = 1 if data.get('claim_weekend') == 'yes' else 0
        high_risk_region = 1 if data.get('high_risk_region') == 'yes' else 0
        young_driver = 1 if customer_age < 25 else 0
        senior_driver = 1 if customer_age > 65 else 0
        is_high_value_claim = 1 if claim_amount > 2000 else 0
        is_quick_claim = 1 if days_since_policy <= 30 else 0
        is_repeat_claimer = 1 if previous_claims >= 2 else 0

        # Encoded categorical features (simplified)
        policy_type = data.get('policy_type', 'Auto')
        policy_type_encoded = {'Auto': 0, 'Home': 1, 'Health': 2, 'Life': 3, 'Travel': 4}.get(policy_type, 0)

        region = data.get('region', 'North')
        region_encoded = {'North': 0, 'South': 1, 'East': 2, 'West': 3, 'Central': 4}.get(region, 0)

        income = data.get('income_group', 'Medium')
        income_encoded = {'Low': 0, 'Medium': 1, 'High': 2}.get(income, 1)

        # Time features (simplified)
        claim_month = datetime.now().month
        claim_day_of_year = datetime.now().timetuple().tm_yday

        # Create feature vector (first 20 features, rest will be zeros for text features)
        input_features = [
            premium_amount, claim_amount, days_since_policy, customer_age,
            previous_claims, claim_to_premium_ratio, claim_weekend, high_risk_region,
            young_driver, senior_driver, claim_amount_log, premium_amount_log,
            claim_month, claim_day_of_year, is_high_value_claim, is_quick_claim,
            is_repeat_claimer, policy_type_encoded, region_encoded, income_encoded
        ]

        # Add zeros for text features (50 features)
        input_features.extend([0] * 50)

        # Convert to numpy array and ensure correct shape
        input_array = np.array(input_features).reshape(1, -1)

        # Make prediction
        fraud_probability = model.predict_proba(input_array)[0][1]
        prediction = "FRAUD" if fraud_probability > 0.5 else "LEGITIMATE"

        # Risk level
        if fraud_probability > 0.8:
            risk_level = "HIGH RISK"
            risk_color = "danger"
        elif fraud_probability > 0.5:
            risk_level = "MEDIUM RISK" 
            risk_color = "warning"
        else:
            risk_level = "LOW RISK"
            risk_color = "success"

        return render_template('result.html', 
                             prediction=prediction,
                             probability=fraud_probability * 100,
                             risk_level=risk_level,
                             risk_color=risk_color,
                             input_data=data)

    except Exception as e:
        return render_template('error.html', error=str(e))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for programmatic access"""
    try:
        data = request.json

        # Process features (simplified version)
        premium_amount = float(data.get('premium_amount', 1000))
        claim_amount = float(data.get('claim_amount', 500))
        customer_age = int(data.get('customer_age', 35))
        previous_claims = int(data.get('previous_claims', 0))
        days_since_policy = int(data.get('days_since_policy', 30))

        # Create simplified feature vector matching the model's expected input
        claim_to_premium_ratio = claim_amount / premium_amount
        claim_amount_log = np.log1p(claim_amount)
        premium_amount_log = np.log1p(premium_amount)
        young_driver = 1 if customer_age < 25 else 0
        senior_driver = 1 if customer_age > 65 else 0
        is_quick_claim = 1 if days_since_policy <= 30 else 0
        is_repeat_claimer = 1 if previous_claims >= 2 else 0

        input_features = [
            premium_amount, claim_amount, days_since_policy, customer_age, previous_claims,
            claim_to_premium_ratio, 0, 0,  # claim_weekend, high_risk_region
            young_driver, senior_driver, claim_amount_log, premium_amount_log,
            9, 258, 0, is_quick_claim, is_repeat_claimer,  # simplified time and binary features
            0, 0, 1  # encoded categorical features
        ] + [0] * 50  # text features

        input_array = np.array(input_features).reshape(1, -1)

        fraud_probability = model.predict_proba(input_array)[0][1]
        prediction = "fraud" if fraud_probability > 0.5 else "legitimate"

        return jsonify({
            'prediction': prediction,
            'fraud_probability': fraud_probability,
            'status': 'success'
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        })

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
