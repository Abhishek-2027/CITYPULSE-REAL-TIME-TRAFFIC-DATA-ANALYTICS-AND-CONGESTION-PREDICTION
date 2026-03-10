#!/usr/bin/env bash
# ============================================================
# CityPulse - Submit Spark Streaming Consumer to YARN
# ============================================================
# Run from project root: bash scripts/start_spark.sh
# ============================================================

set -euo pipefail

SPARK_HOME="${SPARK_HOME:-/usr/local/spark}"
HADOOP_CONF="${HADOOP_CONF_DIR:-$HADOOP_HOME/etc/hadoop}"
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Kafka-Spark connector JAR for Spark 3.5 + Kafka 2.x
KAFKA_JAR="org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0"

echo "=================================================="
echo "  CityPulse - Spark Streaming Consumer"
echo "  SPARK_HOME    : $SPARK_HOME"
echo "  HADOOP_CONF   : $HADOOP_CONF"
echo "  Project root  : $PROJECT_ROOT"
echo "=================================================="

if [ ! -f "$PROJECT_ROOT/consumer/spark_streaming_consumer.py" ]; then
    echo "[ERROR] Consumer script not found"
    exit 1
fi

mkdir -p "$PROJECT_ROOT/logs"

echo "Submitting Spark job to YARN..."
"$SPARK_HOME/bin/spark-submit" \
    --master yarn \
    --deploy-mode client \
    --name "CityPulse-Streaming" \
    --packages "$KAFKA_JAR" \
    --executor-memory 4g \
    --driver-memory  2g \
    --executor-cores 2 \
    --num-executors  2 \
    --conf "spark.sql.shuffle.partitions=8" \
    --conf "spark.serializer=org.apache.spark.serializer.KryoSerializer" \
    --conf "spark.sql.adaptive.enabled=true" \
    --conf "spark.hadoop.fs.defaultFS=hdfs://localhost:9000" \
    --py-files "$PROJECT_ROOT" \
    "$PROJECT_ROOT/consumer/spark_streaming_consumer.py" \
    2>&1 | tee logs/spark_streaming.log

echo "=================================================="
echo "  Spark streaming job finished."
echo "  Log: logs/spark_streaming.log"
echo "=================================================="
