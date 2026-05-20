import pandas as pd

# Load data
df = pd.read_csv("combined.csv", header=None)
df.columns = ["city","timestamp","pm2_5","pm10","no2","o3"]

# Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"], unit='s')

# 🔥 FAKE hourly spacing (for demo)
df = df.sort_values("timestamp")
df["timestamp"] = pd.date_range(start="2024-01-01", periods=len(df), freq="H")

# Save
df.to_csv("hourly_data.csv", index=False)

print("Simulated hourly data:", df.shape)
