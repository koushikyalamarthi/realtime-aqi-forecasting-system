import os
import pandas as pd

# Create local folder
os.system("mkdir -p realtime_data")

# Copy HDFS files locally
os.system("hdfs dfs -get /realtime-aqi/* realtime_data/")

# Read CSV files
all_df = []

for file in os.listdir("realtime_data"):

    if file.endswith(".csv"):

        path = os.path.join("realtime_data", file)

        try:
            df = pd.read_csv(path)

            all_df.append(df)

        except Exception as e:
            print("Error reading:", path, e)

# Check data
if len(all_df) == 0:
    print("No data files found")
    exit()

# Combine
combined = pd.concat(all_df, ignore_index=True)

# Sort
combined = combined.sort_values(["city", "timestamp"])

# Save final dataset
combined.to_csv("live_aqi.csv", index=False)

print("Dataset built successfully!")

print(combined.tail())

