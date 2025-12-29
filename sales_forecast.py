import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

# Load data
df = pd.read_csv("retail_sales.csv")

# Convert date column
df['date'] = pd.to_datetime(df['date'])

# Rename columns for Prophet
df = df.rename(columns={
    "date": "ds",
    "sales": "y"
})

# Create model
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False
)


# Train model
model.fit(df)

# Create future dataframe (30 days forecast)
future = model.make_future_dataframe(periods=30)

# Predict
forecast = model.predict(future)

# Plot forecast
model.plot(forecast)
plt.title("Sales Forecast")
plt.show()
