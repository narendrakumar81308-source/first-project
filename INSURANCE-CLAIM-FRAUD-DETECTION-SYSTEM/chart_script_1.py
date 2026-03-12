import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Load the model results data
df = pd.read_csv("all_model_results.csv")

# Create a bar chart comparing model performance metrics
fig = go.Figure()

# Define colors for the metrics
colors = ['#1FB8CD', '#DB4545', '#2E8B57']
metrics = ['precision', 'recall', 'f1']
metric_labels = ['Precision', 'Recall', 'F1-score']

# Add bars for each metric
for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
    fig.add_trace(go.Bar(
        name=label,
        x=df['model'],
        y=df[metric],
        marker_color=colors[i],
        text=[f'{val:.2f}' for val in df[metric]],
        textposition='outside'
    ))

# Update layout
fig.update_layout(
    title='Model Performance Comparison',
    xaxis_title='Models',
    yaxis_title='Score',
    barmode='group',
    legend=dict(orientation='h', yanchor='bottom', y=1.05, xanchor='center', x=0.5)
)

# Update traces
fig.update_traces(cliponaxis=False)

# Update y-axis to show values from 0 to 1.1 to accommodate text labels
fig.update_yaxes(range=[0, 1.1])

# Rotate x-axis labels for better readability
fig.update_xaxes(tickangle=45)

# Save the chart
fig.write_image("model_performance_chart.png")
fig.write_image("model_performance_chart.svg", format="svg")

fig.show()