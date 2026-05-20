from kafka import KafkaProducer
import requests
import json
import time
from datetime import datetime, timezone

API_KEY = "18d13519af5207584679c05ac1bd9566"

LAT = 17.3850
LON = 78.4867

producer = KafkaProducer(
    bootstrap_servers='10.0.2.3:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

print("Hyderabad Producer Started")

while True:
    try:
        now = int(datetime.now(timezone.utc).timestamp())
        start = now - (72 * 3600)

        url = "http://api.openweathermap.org/data/2.5/air_pollution/history"

        response = requests.get(
            url,
            params={
                "lat": LAT,
                "lon": LON,
                "start": start,
                "end": now,
                "appid": API_KEY
            },
            timeout=30
        )

        data = response.json()

        history = []

        for item in data["list"]:
            comp = item["components"]

            history.append({
                "timestamp": item["dt"],
                "aqi": item["main"]["aqi"],
                "co": comp.get("co", 0),
                "no": comp.get("no", 0),
                "no2": comp.get("no2", 0),
                "o3": comp.get("o3", 0),
                "so2": comp.get("so2", 0),
                "pm2_5": comp.get("pm2_5", 0),
                "pm10": comp.get("pm10", 0),
                "nh3": comp.get("nh3", 0)
            })

        payload = {
            "city": "Hyderabad",
            "history": history
        }

        producer.send("hyderabad-aqi", payload)

        print(f"hyderabad data sent: {len(history)}")

    except Exception as e:
        print("ERROR:", e)

    time.sleep(30)
