from kafka import KafkaProducer
import requests
import time

# 🔑 Put your OpenWeather API key here
API_KEY = "18d13519af5207584679c05ac1bd9566"

# 🌍 Cities (Delhi & Hyderabad)
cities = {
    "Delhi": "28.6139,77.2090",
    "Hyderabad": "17.3850,78.4867"
}

# 📡 Kafka Producer
producer = KafkaProducer(bootstrap_servers='localhost:9092')

print("Starting AQI Producer...")

while True:
    for city, coord in cities.items():
        lat, lon = coord.split(",")

        url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={API_KEY}"

        try:
            response = requests.get(url).json()

            # 🔍 DEBUG (optional)
            print("Response:", response)

            # ❌ If API fails
            if "list" not in response:
                print("API ERROR:", response)
                continue

            # ✅ Extract data
            data = response["list"][0]

            pm25 = data["components"]["pm2_5"]
            pm10 = data["components"]["pm10"]
            no2 = data["components"]["no2"]
            o3 = data["components"]["o3"]

            timestamp = int(time.time())

            message = f"{city},{timestamp},{pm25},{pm10},{no2},{o3}"

            # 📤 Send to Kafka
            producer.send("aqi-data", message.encode())

            print("Sent:", message)

        except Exception as e:
            print("Error:", e)

    # ⏱️ Wait 10 seconds
    time.sleep(10)
