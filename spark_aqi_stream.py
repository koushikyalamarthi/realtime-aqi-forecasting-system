from pyspark.sql import SparkSession
from pyspark.sql.functions import split, col

spark = SparkSession.builder \
    .appName("AQI Streaming") \
    .getOrCreate()

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers","localhost:9092") \
    .option("subscribe","aqi-data") \
    .load()

data = df.selectExpr("CAST(value AS STRING)")

data = data.select(
    split(col("value"),",").getItem(0).alias("city"),
    split(col("value"),",").getItem(1).alias("timestamp"),
    split(col("value"),",").getItem(2).alias("pm2_5"),
    split(col("value"),",").getItem(3).alias("pm10"),
    split(col("value"),",").getItem(4).alias("no2"),
    split(col("value"),",").getItem(5).alias("o3")
)

query = data.writeStream \
    .outputMode("append") \
    .format("csv") \
    .option("path","hdfs://master:9000/aqi-output") \
    .option("checkpointLocation","/tmp/aqi-checkpoint") \
    .start()

query.awaitTermination()
