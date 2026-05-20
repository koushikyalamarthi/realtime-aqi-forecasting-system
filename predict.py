import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# Load model
model = load_model("aqi_model.h5", compile=False)

# Load dataset

df = pd.read_csv("hourly_data.csv")

features = ["pm2_5", "pm10", "no2", "o3"]

# Cities available
cities = df["city"].unique()

print("\n========== CITY-WISE AQI PREDICTIONS ==========")

for city in cities:

    city_df = df[df["city"] == city]

    if len(city_df) < 10:
        print(f"Not enough data for {city}")
        continue

    data = city_df[features].values

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    # Last 10 rows
    sample = scaled[-10:]

    sample = np.expand_dims(sample, axis=0)

    prediction = model.predict(sample, verbose=0)

    # Convert back approximately
    predicted_pm25 = prediction[0][0] * 100

    # AQI category
    if predicted_pm25 <= 50:
        level = "Good"
    elif predicted_pm25 <= 100:
        level = "Satisfactory"
    elif predicted_pm25 <= 200:
        level = "Moderate"
    elif predicted_pm25 <= 300:
        level = "Poor"
    else:
        level = "Severe"

    latest_pm25 = city_df.iloc[-1]["pm2_5"]

    print(f"\nCity: {city}")
    print(f"Current PM2.5: {latest_pm25}")
    print(f"Predicted Next Hour PM2.5: {predicted_pm25:.2f}")
    print(f"Predicted AQI Level: {level}")
