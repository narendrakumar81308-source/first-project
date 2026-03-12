import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Load the dataset
df = pd.read_csv('insurance_fraud_dataset.csv')

# Check the data structure
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print("is_fraud value counts:")
print(df['is_fraud'].value_counts())

# Create fraud vs non-fraud distribution
fraud_counts = df['is_fraud'].value_counts().sort_index()

# Create labels
labels = ['Non-fraud', 'Fraud']
values = [fraud_counts[0], fraud_counts[1]]
colors = ['#1FB8CD', '#DB4545']  # Using the brand colors

# Create bar chart
fig = go.Figure(data=[
    go.Bar(x=labels, y=values, 
           marker_color=colors,
           text=values,
           textposition='auto',
           hovertemplate='<b>%{x}</b><br>Count: %{y}<br>Percentage: %{customdata:.1f}%<extra></extra>',
           customdata=[v/sum(values)*100 for v in values])
])

# Update layout
fig.update_layout(
    title='Fraud vs Non-Fraud Claims',
    xaxis_title='Claim Type',
    yaxis_title='Count'
)

# Update traces
fig.update_traces(cliponaxis=False)

# Save the chart
fig.write_image("fraud_distribution.png")
fig.write_image("fraud_distribution.svg", format="svg")

fig.show()