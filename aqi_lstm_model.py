import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# Load dataset
# Make sure hourly_data.csv contains:
# city,timestamp,pm2_5,pm10,no2,o3

df = pd.read_csv("hourly_data.csv")

features = ["pm2_5", "pm10", "no2", "o3"]

# Scale data
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[features])

X = []
y = []

# Create sequences
for i in range(10, len(scaled)):
    X.append(scaled[i-10:i])
    y.append(scaled[i][0])

X = np.array(X)
y = np.array(y)

print("Training shape:", X.shape)

# LSTM Model
model = Sequential([
LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
LSTM(32),
Dense(1)
])

model.compile(optimizer='adam', loss='mse')

model.fit(X, y, epochs=5, batch_size=16)

# Save model
model.save("aqi_model.h5")

print("Model trained and saved successfully!")
