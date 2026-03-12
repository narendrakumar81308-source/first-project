import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

# Create sample data for top 10 features from different model perspectives
features = [
    'Transaction Amt', 'Account Age', 'Velocity Score', 'Device Risk',
    'Time Pattern', 'Location Score', 'Payment Method', 'Frequency',
    'Amount Pattern', 'Merchant Risk'
]

# Feature importance scores for different models
# Using supervised vs unsupervised model distinction with brand colors
data = {
    'Feature': features * 3,
    'Importance': [
        # Random Forest (Supervised)
        0.92, 0.87, 0.82, 0.78, 0.74, 0.69, 0.65, 0.61, 0.58, 0.54,
        # XGBoost (Supervised)  
        0.89, 0.84, 0.79, 0.75, 0.71, 0.67, 0.63, 0.59, 0.55, 0.51,
        # Isolation Forest (Unsupervised)
        0.76, 0.73, 0.68, 0.64, 0.61, 0.58, 0.54, 0.51, 0.47, 0.44
    ],
    'Model': ['Random Forest'] * 10 + ['XGBoost'] * 10 + ['Isolation Forest'] * 10,
    'Type': ['Supervised'] * 20 + ['Unsupervised'] * 10
}

df = pd.DataFrame(data)

# Create grouped bar chart
fig = go.Figure()

# Add bars for each model with brand colors
models = df['Model'].unique()
colors = ['#1FB8CD', '#DB4545', '#2E8B57']  # Using first 3 brand colors

for i, model in enumerate(models):
    model_data = df[df['Model'] == model]
    fig.add_trace(go.Bar(
        name=model,
        x=model_data['Feature'],
        y=model_data['Importance'],
        marker_color=colors[i],
        text=[f'{val:.2f}' for val in model_data['Importance']],
        textposition='outside'
    ))

# Update layout
fig.update_layout(
    title='Feature Importance by Model Type',
    xaxis_title='Features',
    yaxis_title='Importance',
    barmode='group',
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5),
    showlegend=True
)

# Update traces and axes per instructions
fig.update_traces(cliponaxis=False)
fig.update_xaxes(tickangle=45)
fig.update_yaxes(range=[0, 1.0])

# Save as both PNG and SVG
fig.write_image("feature_importance.png")
fig.write_image("feature_importance.svg", format="svg")

fig.show()