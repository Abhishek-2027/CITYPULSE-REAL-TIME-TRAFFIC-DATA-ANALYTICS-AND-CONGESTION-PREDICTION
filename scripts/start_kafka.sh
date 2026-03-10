#!/usr/bin/env bash
# ============================================================
# CityPulse - Start Kafka + ZooKeeper
# ============================================================
# Run from project root: bash scripts/start_kafka.sh
# ============================================================

set -euo pipefail

KAFKA_HOME="${KAFKA_HOME:-$HOME/kafka_2.13-3.6.1}"
TOPIC="raw-traffic-data"

echo "=================================================="
echo "  CityPulse - Starting Kafka Infrastructure"
echo "  KAFKA_HOME: $KAFKA_HOME"
echo "=================================================="

if [ ! -d "$KAFKA_HOME" ]; then
    echo "[ERROR] Kafka not found at $KAFKA_HOME"
    echo "  Set KAFKA_HOME env var or install Kafka:"
    echo "  wget https://archive.apache.org/dist/kafka/3.6.1/kafka_2.13-3.6.1.tgz"
    echo "  tar -xvzf kafka_2.13-3.6.1.tgz"
    exit 1
fi

# Kill any existing Kafka/ZK processes
echo "[1/4] Stopping any existing Kafka/ZooKeeper processes..."
pkill -f "zookeeper" 2>/dev/null || true
pkill -f "kafka"     2>/dev/null || true
sleep 2

# Start ZooKeeper
echo "[2/4] Starting ZooKeeper..."
"$KAFKA_HOME/bin/zookeeper-server-start.sh" \
    "$KAFKA_HOME/config/zookeeper.properties" \
    > logs/zookeeper.log 2>&1 &
ZK_PID=$!
echo "  ZooKeeper PID: $ZK_PID"
sleep 4

# Verify ZooKeeper started
if ! kill -0 $ZK_PID 2>/dev/null; then
    echo "[ERROR] ZooKeeper failed to start. Check logs/zookeeper.log"
    exit 1
fi

# Start Kafka
echo "[3/4] Starting Kafka..."
"$KAFKA_HOME/bin/kafka-server-start.sh" \
    "$KAFKA_HOME/config/server.properties" \
    > logs/kafka.log 2>&1 &
KAFKA_PID=$!
echo "  Kafka PID: $KAFKA_PID"
sleep 6

# Verify Kafka started
if ! kill -0 $KAFKA_PID 2>/dev/null; then
    echo "[ERROR] Kafka failed to start. Check logs/kafka.log"
    exit 1
fi

# Create topic
echo "[4/4] Creating Kafka topic: $TOPIC..."
"$KAFKA_HOME/bin/kafka-topics.sh" \
    --create \
    --topic "$TOPIC" \
    --bootstrap-server localhost:9092 \
    --partitions 3 \
    --replication-factor 1 \
    --if-not-exists \
    2>/dev/null || true

# Verify topic
echo "  Available topics:"
"$KAFKA_HOME/bin/kafka-topics.sh" \
    --list \
    --bootstrap-server localhost:9092 2>/dev/null

echo ""
echo "=================================================="
echo "  ✅ Kafka is READY"
echo "  Bootstrap server: localhost:9092"
echo "  Topic: $TOPIC (3 partitions)"
echo "  ZooKeeper log: logs/zookeeper.log"
echo "  Kafka log:     logs/kafka.log"
echo "=================================================="
