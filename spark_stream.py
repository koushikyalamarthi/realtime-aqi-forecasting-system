
from pyspark.sql import SparkSession
import json
import torch
import numpy as np
import pickle

from model import *
from inference import run_inference

# ---------------------------------------------------
# SPARK SESSION
# ---------------------------------------------------

spark = SparkSession.builder \
    .appName("RealtimeAQIInference") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# ---------------------------------------------------
# READ FROM KAFKA
# ---------------------------------------------------

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "10.0.2.3:9092") \
    .option("subscribe", "delhi-aqi,hyderabad-aqi") \
    .option("startingOffsets", "earliest") \
    .load()

json_df = df.selectExpr("CAST(value AS STRING) as json_data")

# ---------------------------------------------------
# PROCESS BATCH
# ---------------------------------------------------

def process_batch(batch_df, batch_id):

    rows = batch_df.collect()

    print("================================")
    print("BATCH RECEIVED")
    print("ROWS:", len(rows))
    print("================================")

    # Load existing predictions
    try:
        with open("predictions.json", "r") as f:
            predictions = json.load(f)
    except:
        predictions = {}

    # Process each row
    for row in rows:

        data = json.loads(row["json_data"])

        print(row["json_data"][:200])

        city = data["city"]

        history = data["history"]

        result = run_inference(history)

        # Update only that city
        predictions[city] = result

        print(f"{city} forecast updated")

    # Save updated predictions
    with open("predictions.json", "w") as f:
        json.dump(predictions, f)

# ---------------------------------------------------
# START STREAM
# ---------------------------------------------------

query = json_df.writeStream \
    .foreachBatch(process_batch) \
    .start()

print("Realtime Spark Inference Started")

query.awaitTermination()


