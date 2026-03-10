"""
CityPulse - Spark Structured Streaming Consumer
=================================================
Reads from Kafka topic, applies preprocessing + feature engineering,
performs KMeans clustering for congestion labeling, buffers to temp
storage, and writes to HDFS warehouse.

Paper Section 3.2:
  - Kafka consumer buffers incoming messages in batches of 500
  - Applies data cleaning, feature engineering, and KMeans clustering
  - Temporary results stored locally before writing to data warehouse
  - Processed results saved to CSV and stored in warehouse for ML training

Paper Section 5:
  - Peak throughput: ~320,000 records/min
  - Average latency: 3.2s per 100K-record batch
  - Resource: 65-75% CPU, 8.2GB RAM
"""

import os
import sys
import logging
import time

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    FloatType, IntegerType, StringType
)
from pyspark.ml.clustering import KMeans, KMeansModel
from pyspark.ml.feature import VectorAssembler

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from consumer.preprocessing import preprocess, validate_schema
from consumer.feature_engineering import assemble_features

# ─── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/consumer.log", mode="a"),
    ],
)
logger = logging.getLogger("CityPulse.Consumer")
os.makedirs("logs", exist_ok=True)


# ─── Configuration ───────────────────────────────────────────────────────────────
KAFKA_BOOTSTRAP   = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC       = os.getenv("KAFKA_TOPIC", "raw-traffic-data")
HDFS_WAREHOUSE    = os.getenv("HDFS_WAREHOUSE", "hdfs://localhost:9000/citypulse/warehouse")
HDFS_TEMP         = os.getenv("HDFS_TEMP", "hdfs://localhost:9000/citypulse/temp")
CHECKPOINT_DIR    = "hdfs://localhost:9000/citypulse/checkpoints/consumer"
LOCAL_TEMP        = "data/temp/spark_batches"
LOCAL_WAREHOUSE   = "data/processed/processed_traffic.csv"
KMEANS_MODEL_PATH = "ml/saved_models/kmeans_model"

# Paper: max 100K records per batch triggers ~3.2s latency
MAX_OFFSETS_PER_TRIGGER = 100_000


# ─── Kafka JSON Schema ────────────────────────────────────────────────────────────
TRAFFIC_SCHEMA = StructType([
    StructField("v_Vel",         FloatType(),   True),
    StructField("v_Acc",         FloatType(),   True),
    StructField("Space_Headway", FloatType(),   True),
    StructField("Time_Headway",  FloatType(),   True),
    StructField("Lane_ID",       FloatType(),   True),   # Float to handle NaN from JSON
    StructField("Section_ID",    FloatType(),   True),
])


# ─── Spark Session ────────────────────────────────────────────────────────────────
def create_spark_session() -> SparkSession:
    """
    Create SparkSession tuned for CityPulse streaming workload.
    Runs on YARN (you already have Hadoop+YARN).
    """
    logger.info("Creating SparkSession (master=yarn)...")

    spark = (
        SparkSession.builder
        .appName("CityPulse-Streaming")
        .master("yarn")
        .config("spark.executor.memory",                    "4g")
        .config("spark.driver.memory",                      "2g")
        .config("spark.executor.instances",                 "2")
        .config("spark.executor.cores",                     "2")
        # Shuffle partitions tuned for our data volume
        .config("spark.sql.shuffle.partitions",             "8")
        # Kryo serializer for better performance
        .config("spark.serializer",                         "org.apache.spark.serializer.KryoSerializer")
        # Adaptive query execution (Spark 3+)
        .config("spark.sql.adaptive.enabled",               "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        # HDFS
        .config("spark.hadoop.fs.defaultFS",                "hdfs://localhost:9000")
        # Kafka-Spark packages (must be in SPARK_HOME/jars or passed via --packages)
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")
    logger.info(f"SparkSession created. Version: {spark.version}")
    return spark


# ─── KMeans Congestion Labeling ───────────────────────────────────────────────────
def train_or_load_kmeans(df: DataFrame, spark: SparkSession) -> KMeansModel:
    """
    Train KMeans (k=3) on incoming data or load existing model.

    Paper Section 3.2:
    'KMeans clustering for unsupervised congestion label generation'
    3 clusters → Low / Medium / High congestion
    """
    if os.path.exists(KMEANS_MODEL_PATH):
        logger.info(f"Loading existing KMeans model from {KMEANS_MODEL_PATH}...")
        return KMeansModel.load(KMEANS_MODEL_PATH)

    logger.info("Training KMeans (k=3) for congestion labeling...")

    assembler = VectorAssembler(
        inputCols=["v_Vel", "v_Acc", "Space_Headway", "Time_Headway"],
        outputCol="features",
        handleInvalid="skip"
    )
    assembled = assembler.transform(df)

    kmeans = KMeans(
        k=3,
        featuresCol="features",
        predictionCol="cluster",
        maxIter=100,
        seed=42,
    )
    model = kmeans.fit(assembled)
    model.save(KMEANS_MODEL_PATH)
    logger.info(f"KMeans model saved to {KMEANS_MODEL_PATH}")

    # Log cluster centers for inspection
    centers = model.clusterCenters()
    for i, c in enumerate(centers):
        logger.info(f"  Cluster {i} center: v_Vel={c[0]:.1f}, v_Acc={c[1]:.2f}, "
                    f"Space_Headway={c[2]:.1f}, Time_Headway={c[3]:.2f}")

    return model


def map_cluster_to_label(df: DataFrame, kmeans_model: KMeansModel) -> DataFrame:
    """
    Map KMeans cluster IDs to meaningful congestion labels.

    The mapping is determined by cluster center velocity (v_Vel):
      - Highest v_Vel centroid → Low congestion
      - Middle v_Vel centroid  → Medium congestion
      - Lowest v_Vel centroid  → High congestion

    This matches the paper's three-class output: Low, Medium, High.
    """
    centers    = kmeans_model.clusterCenters()
    # v_Vel is index 0 in the feature vector
    vel_order  = sorted(range(3), key=lambda i: centers[i][0], reverse=True)
    label_map  = {vel_order[0]: "Low", vel_order[1]: "Medium", vel_order[2]: "High"}

    logger.info(f"Cluster → Label mapping: {label_map}")

    mapping_expr = F.create_map(
        *[item for k, v in label_map.items()
          for item in (F.lit(k), F.lit(v))]
    )

    return df.withColumn(
        "congestion_label",
        mapping_expr[F.col("cluster")]
    )


# ─── Batch Processing Function ────────────────────────────────────────────────────
batch_counter  = [0]
kmeans_model   = [None]
total_records  = [0]
pipeline_start = [time.time()]


def process_batch(batch_df: DataFrame, batch_id: int) -> None:
    """
    Process each micro-batch from Kafka:
    1. Preprocess (fill nulls, cast types)
    2. Assemble ML features
    3. Apply KMeans clustering for congestion labels
    4. Write to temp storage, then to HDFS warehouse
    """
    if batch_df.isEmpty():
        logger.debug(f"Batch {batch_id}: empty, skipping.")
        return

    batch_start   = time.time()
    batch_counter[0] += 1

    # ── Step 1: Preprocess ──────────────────────────────────────────────────────
    clean_df = preprocess(batch_df)

    # ── Step 2: Feature Assembly ─────────────────────────────────────────────
    featured_df = assemble_features(clean_df)

    # ── Step 3: KMeans clustering (train once on first large batch, reuse after)
    if kmeans_model[0] is None:
        kmeans_model[0] = train_or_load_kmeans(featured_df, batch_df.sparkSession)

    clustered_df   = kmeans_model[0].transform(featured_df)
    labeled_df     = map_cluster_to_label(clustered_df, kmeans_model[0])

    # ── Step 4: Select output columns ────────────────────────────────────────
    output_df = labeled_df.select(
        "v_Vel", "v_Acc", "Space_Headway", "Time_Headway",
        "Lane_ID", "Section_ID",
        "cluster", "congestion_label"
    )

    row_count        = output_df.count()
    total_records[0] += row_count

    # ── Step 5: Write to temp storage (paper: temporary data storage layer) ──
    temp_path = f"{LOCAL_TEMP}/batch_{batch_id}"
    os.makedirs(temp_path, exist_ok=True)
    (output_df
     .coalesce(1)
     .write
     .mode("overwrite")
     .option("header", "true")
     .csv(temp_path))

    # ── Step 6: Write to HDFS warehouse (append mode) ─────────────────────────
    try:
        (output_df
         .write
         .mode("append")
         .parquet(f"{HDFS_WAREHOUSE}/traffic_processed"))
        logger.info(f"Batch {batch_id}: written {row_count:,} rows to HDFS warehouse.")
    except Exception as e:
        logger.warning(f"HDFS write failed, falling back to local CSV: {e}")
        (output_df
         .coalesce(1)
         .write
         .mode("append")
         .option("header", "true")
         .csv("data/processed/"))

    # ── Metrics ───────────────────────────────────────────────────────────────
    batch_elapsed = time.time() - batch_start
    total_elapsed = time.time() - pipeline_start[0]
    throughput    = (total_records[0] / total_elapsed) * 60 if total_elapsed > 0 else 0

    logger.info(
        f"[Batch {batch_id:4d}] "
        f"rows={row_count:>8,} | "
        f"batch_time={batch_elapsed:.2f}s | "
        f"total_processed={total_records[0]:>11,} | "
        f"throughput={throughput:>9,.0f} rec/min"
    )


# ─── Streaming Pipeline ───────────────────────────────────────────────────────────
def run_streaming_pipeline(spark: SparkSession) -> None:
    """
    Main Spark Structured Streaming pipeline.
    Reads from Kafka → processes → writes to temp + HDFS warehouse.
    """
    logger.info("Starting Spark Structured Streaming pipeline...")
    logger.info(f"  Kafka brokers : {KAFKA_BOOTSTRAP}")
    logger.info(f"  Kafka topic   : {KAFKA_TOPIC}")
    logger.info(f"  HDFS warehouse: {HDFS_WAREHOUSE}")

    # ── Read from Kafka ──────────────────────────────────────────────────────
    raw_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe",               KAFKA_TOPIC)
        .option("startingOffsets",         "latest")
        .option("maxOffsetsPerTrigger",    MAX_OFFSETS_PER_TRIGGER)
        .option("failOnDataLoss",          "false")
        .load()
    )

    # ── Parse JSON value from Kafka ────────────────────────────────────────
    parsed_df = (
        raw_df
        .select(
            F.from_json(
                F.col("value").cast("string"),
                TRAFFIC_SCHEMA
            ).alias("data"),
            F.col("timestamp").alias("kafka_timestamp")
        )
        .select("data.*", "kafka_timestamp")
    )

    # ── Write stream with foreachBatch ────────────────────────────────────
    query = (
        parsed_df.writeStream
        .foreachBatch(process_batch)
        .trigger(processingTime="5 seconds")    # 5s trigger matches paper latency target
        .option("checkpointLocation", CHECKPOINT_DIR)
        .start()
    )

    logger.info("Streaming query started. Press Ctrl+C to stop.")

    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        logger.info("Streaming stopped by user.")
        query.stop()
    except Exception as e:
        logger.exception(f"Streaming error: {e}")
        query.stop()
        raise


# ─── Entry Point ─────────────────────────────────────────────────────────────────
def main():
    logger.info("CityPulse Spark Streaming Consumer Starting...")
    spark = create_spark_session()

    try:
        run_streaming_pipeline(spark)
    finally:
        spark.stop()
        logger.info("SparkSession stopped.")


if __name__ == "__main__":
    main()
