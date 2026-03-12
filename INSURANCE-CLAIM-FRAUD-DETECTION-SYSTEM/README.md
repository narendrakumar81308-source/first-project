# 🛡️ Insurance Fraud Detection System

A comprehensive machine learning solution for detecting insurance claim fraud with explainable AI capabilities.
<img width="826" height="556" alt="image" src="https://github.com/user-attachments/assets/cbbd85eb-ed31-492b-a27f-bf68c26c1fea" />
<img width="829" height="530" alt="image" src="https://github.com/user-attachments/assets/dfd877bf-1ae1-4ca6-aa6c-abc753d4d730" />
<img width="1210" height="814" alt="image" src="https://github.com/user-attachments/assets/3e0d6860-212a-4f3b-911f-1ef919859b49" />

## 🌟 Features

- **AI-Powered Detection**: Uses Logistic Regression with SMOTE for handling class imbalance
- **High Performance**: 81.9% recall rate with 94.5% AUC score
- **Explainable AI**: SHAP and LIME provide clear explanations for predictions
- **Real-time Analysis**: Instant fraud probability scoring
- **Web Interface**: User-friendly Flask application
- **RESTful API**: Easy integration with existing systems
- **Comprehensive Analysis**: Processes 70+ features including text analysis

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| AUC Score | 94.54% |
| Recall | 81.87% |
| Precision | 66.50% |
| F1-Score | 73.39% |
| False Negative Rate | 18.12% |

## 🚀 Quick Start

### Installation

1. Clone the repository or download the files
2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Application

1. Start the Flask server:
```bash
python app.py
```

2. Open your browser and navigate to:
```
http://localhost:5000
```

## 💻 Usage

### Web Interface

1. Visit the home page
2. Fill out the claim information form
3. Click "Analyze Claim for Fraud"
4. Review the results and recommendations

### API Usage

```python
import requests

url = "http://localhost:5000/api/predict"
data = {
    "premium_amount": 1000,
    "claim_amount": 2500,
    "customer_age": 45,
    "previous_claims": 3,
    "days_since_policy": 15
}

response = requests.post(url, json=data)
result = response.json()
print(f"Prediction: {result['prediction']}")
print(f"Fraud Probability: {result['fraud_probability']:.2%}")
```

## 🔍 Key Fraud Indicators

The model identifies fraud based on several key patterns:

1. **Previous Claims**: High number of previous claims (strongest indicator)
2. **Claim Amount**: Unusually high claim amounts relative to premium
3. **Quick Claims**: Claims filed soon after policy issue (< 30 days)
4. **Text Patterns**: Suspicious language in accident descriptions
5. **Claim Ratios**: High claim-to-premium ratios
6. **Customer Demographics**: Age and region patterns

## 🧠 Machine Learning Pipeline

1. **Data Generation**: Synthetic dataset with realistic fraud patterns
2. **Feature Engineering**: 70+ features including text analysis (TF-IDF)
3. **Class Balance**: SMOTE oversampling for minority class
4. **Model Training**: Multiple algorithms compared
5. **Explainability**: SHAP and LIME for interpretability
6. **Deployment**: Flask web application

## 📁 Project Structure

```
├── app.py                          # Main Flask application
├── fraud_detection_model.pkl       # Trained ML model
├── requirements.txt                # Python dependencies
├── templates/                      # HTML templates
│   ├── base.html                   # Base template
│   ├── index.html                  # Home page
│   ├── result.html                 # Results page
│   ├── about.html                  # About page
│   └── error.html                  # Error page
├── insurance_fraud_dataset.csv     # Original dataset
├── insurance_fraud_processed.csv   # Processed dataset
├── all_model_results.csv          # Model comparison results
├── shap_feature_importance.csv    # SHAP analysis results
├── lime_explanations.csv          # LIME explanations
└── fraud_detection_summary.json   # Project summary
```

## 🔧 Technical Details

### Algorithms Used

- **Logistic Regression**: Best overall performance (highest recall)
- **Random Forest**: Good precision (91.27%)
- **XGBoost**: Excellent precision (96.69%)
- **Isolation Forest**: Unsupervised anomaly detection
- **Neural Network Autoencoder**: Deep learning approach

### Feature Engineering

- **Numerical Features**: Premium amount, claim amount, customer age, etc.
- **Derived Features**: Claim-to-premium ratio, time since policy issue
- **Binary Features**: Weekend claims, high-risk regions, age groups
- **Text Features**: TF-IDF analysis of accident descriptions
- **Temporal Features**: Claim month, day of year

## 📈 Business Impact

- **Cost Savings**: Automated fraud detection reduces investigation costs
- **Risk Mitigation**: Early identification of fraudulent claims
- **Efficiency**: Streamlined claims processing workflow
- **Compliance**: Explainable predictions for regulatory requirements

## 🛠️ Customization

The system can be customized for different insurance types or requirements:

1. **Feature Selection**: Modify feature engineering pipeline
2. **Thresholds**: Adjust fraud probability thresholds
3. **Models**: Replace or ensemble different algorithms
4. **UI/UX**: Customize Flask templates and styling

## 📝 License

This project is for educational and demonstration purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and enhancement requests.

## 📞 Support

For questions or support, please refer to the documentation or create an issue.
