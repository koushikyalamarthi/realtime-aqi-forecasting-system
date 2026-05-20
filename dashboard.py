import streamlit as st
import requests
import pandas as pd

st.set_page_config(layout="wide")

st.title("Real-Time AQI Forecast Dashboard")

# Fetch predictions from Flask server
try:
    response = requests.get("http://localhost:5000/api/forecast")

    if response.status_code != 200:
        st.error("Failed to fetch predictions from server")
        st.stop()

    data = response.json()

except Exception as e:
    st.error(f"Server connection error: {e}")
    st.stop()

# Check if predictions exist
if not data:
    st.warning("No prediction data available yet")
    st.stop()

# Display predictions city-wise
for city, forecast in data.items():

    st.header(city)

    # Ensure forecast is not empty
    if not forecast or len(forecast) == 0:
        st.warning(f"No forecast available for {city}")
        continue

    # Convert to dataframe
    forecast_df = pd.DataFrame({
        "Hour": list(range(1, len(forecast) + 1)),
        "AQI": forecast
    })

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Current Predicted AQI",
            round(float(forecast[0]), 2)
        )

    with col2:
        st.metric(
            "Average 24h AQI",
            round(float(sum(forecast) / len(forecast)), 2)
        )

    st.subheader("24-Hour AQI Forecast")

    st.dataframe(forecast_df)

    st.line_chart(
        forecast_df.set_index("Hour")
    )

    st.divider()
