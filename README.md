# 🌍 Real-Time Distributed AQI Forecasting System

## 🚀 Project Overview

This project is a **Real-Time Distributed AQI Forecasting System** built using:

* Apache Kafka
* Apache Spark Structured Streaming
* Hadoop HDFS & YARN
* Deep Learning (TCT-Net)
* Flask API
* Streamlit Dashboard
* OpenWeather AQI API

The system continuously collects AQI data for multiple cities, processes the stream in real time, performs AI-based AQI forecasting, and visualizes the results through an interactive dashboard.

---

# 🏗️ System Architecture

> Add the generated architecture image below.

```markdown
![Architecture](architecture.png)
```

---

# ⚙️ Technologies Used

| Technology                        | Purpose                       |
| --------------------------------- | ----------------------------- |
| Python                            | Core programming language     |
| Apache Kafka                      | Real-time streaming pipeline  |
| Apache Spark Structured Streaming | Stream processing             |
| Hadoop HDFS                       | Distributed storage           |
| Hadoop YARN                       | Cluster resource management   |
| PyTorch                           | Deep learning model inference |
| Flask                             | REST API server               |
| Streamlit                         | Real-time dashboard           |
| OpenWeather API                   | AQI data source               |

---

# 🧠 System Workflow

## 1. AQI Data Collection

* Producers running on worker nodes fetch 72-hour AQI history from OpenWeather API.
* Data is collected every 30 seconds.

## 2. Kafka Streaming

* AQI data is sent to Kafka topics:

  * `delhi-aqi`
  * `hyderabad-aqi`

## 3. Spark Structured Streaming

Spark consumes the Kafka stream and performs:

* Data preprocessing
* Missing value handling
* Feature engineering
* Sequence generation
* AI model inference

## 4. Deep Learning Forecasting

The TCT-Net model predicts:

* Next 24 hours AQI forecast

## 5. Prediction Storage

Forecasts are stored in:

```bash
predictions.json
```

## 6. Flask API

Flask exposes prediction results using:

```bash
/api/forecast
```

## 7. Streamlit Dashboard

Dashboard visualizes:

* Live AQI forecasts
* Multi-city comparison
* Forecast charts

---

# 🖥️ Cluster Architecture

## Master Node

Runs:

* NameNode
* ResourceManager
* Kafka Broker
* Spark Driver

## Worker Nodes

Runs:

* DataNode
* NodeManager
* AQI Producers

---

# 📂 Project Structure

```bash
aqi_project/
│
├── dashboard.py
├── server.py
├── spark_stream.py
├── inference.py
├── preprocess.py
├── model.py
├── predictions.json
│
├── delhi_producer.py
├── hyderabad_producer.py
│
├── models/
├── checkpoints/
├── scalers/
├── data/
│
├── architecture.png
└── README.md
```

---

# ▶️ How to Run the Project

## 1. Start Hadoop

```bash
start-dfs.sh
start-yarn.sh
```

---

## 2. Start Kafka & Zookeeper

```bash
bin/zookeeper-server-start.sh config/zookeeper.properties
```

```bash
bin/kafka-server-start.sh config/server.properties
```

---

## 3. Start Producers

### Delhi Producer

```bash
python3 delhi_producer.py
```

### Hyderabad Producer

```bash
python3 hyderabad_producer.py
```

---

## 4. Start Spark Streaming

```bash
spark-submit \
--master yarn \
--deploy-mode client \
--packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
spark_stream.py
```

---

## 5. Start Flask API

```bash
python3 server.py
```

---

## 6. Start Streamlit Dashboard

```bash
streamlit run dashboard.py
```

---

# 📊 Spark UI & YARN UI

## Spark UI

```bash
http://localhost:4040
```

## YARN UI

```bash
http://localhost:8088
```

---

# 🌟 Features

* Real-time AQI streaming
* Distributed processing using Spark
* Multi-node Hadoop cluster
* Kafka-based streaming architecture
* Deep learning AQI forecasting
* REST API integration
* Interactive dashboard
* Multi-city support

---

# 📈 Future Improvements

* Add more cities
* Docker deployment
* Kubernetes orchestration
* GPU inference support
* Historical prediction database
* Alert notification system

---

# 👨‍💻 Author

Koushik Yalamarthi

---

# 📜 License

This project is for educational and research purposes.
# realtime-aqi-forecasting-system
