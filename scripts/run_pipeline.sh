#!/usr/bin/env bash
# ============================================================
# CityPulse - Full Pipeline Runner
# ============================================================
# Runs all pipeline stages in the correct order:
#
#   Step 0: Install Python dependencies
#   Step 1: Generate synthetic dataset (11M records)
#   Step 2: Start Kafka + ZooKeeper
#   Step 3: Run Kafka producer (send data)
#   Step 4: Run Spark streaming consumer (process + label)
#   Step 5: Train ML model (KMeans + Random Forest)
#   Step 6: Evaluate model + generate plots
#   Step 7: Start Flask API
#   Step 8: Start React frontend
#
# Usage:
#   bash scripts/run_pipeline.sh [--skip-data] [--skip-spark]
#
# Options:
#   --skip-data    Skip data generation (use existing data)
#   --skip-spark   Skip Spark streaming (use existing processed data)
#   --ml-only      Only run ML training + Flask API + React
# ============================================================

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

SKIP_DATA=false
SKIP_SPARK=false
ML_ONLY=false

for arg in "$@"; do
    case $arg in
        --skip-data)  SKIP_DATA=true  ;;
        --skip-spark) SKIP_SPARK=true ;;
        --ml-only)    ML_ONLY=true; SKIP_DATA=true; SKIP_SPARK=true ;;
    esac
done

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║          CityPulse Pipeline Starting             ║"
echo "║   Real-Time Traffic Analytics & Prediction       ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# ── Step 0: Install dependencies ─────────────────────────────────────────────
echo "━━━ [Step 0] Installing Python dependencies ━━━━━━━━━━━━━━━━━━"
pip install -r requirements.txt -q
echo "  ✅ Dependencies installed"

# ── Step 1: Generate data ─────────────────────────────────────────────────────
if [ "$SKIP_DATA" = false ]; then
    echo ""
    echo "━━━ [Step 1] Generating 11M synthetic traffic records ━━━━━━━━"
    if [ -f "data/raw/traffic_data.csv" ]; then
        echo "  Dataset already exists. Skipping. (Delete to regenerate)"
    else
        python data/generate_traffic_data.py
        echo "  ✅ Dataset generated: data/raw/traffic_data.csv"
    fi
else
    echo "━━━ [Step 1] SKIPPED (--skip-data)"
fi

# ── Step 2: Start Kafka ──────────────────────────────────────────────────────
if [ "$SKIP_SPARK" = false ]; then
    echo ""
    echo "━━━ [Step 2] Starting Kafka + ZooKeeper ━━━━━━━━━━━━━━━━━━━━━"
    bash scripts/start_kafka.sh
    echo "  ✅ Kafka ready"

    # ── Step 3: Start Spark consumer in background ─────────────────────────
    echo ""
    echo "━━━ [Step 3] Starting Spark Streaming Consumer ━━━━━━━━━━━━━━"
    bash scripts/start_spark.sh &
    SPARK_PID=$!
    echo "  Spark consumer PID: $SPARK_PID"
    sleep 10   # Give Spark time to connect to Kafka

    # ── Step 4: Run Kafka producer ────────────────────────────────────────
    echo ""
    echo "━━━ [Step 4] Sending data via Kafka Producer ━━━━━━━━━━━━━━━━"
    python producer/kafka_producer.py
    echo "  ✅ Producer complete"

    echo "  Waiting for Spark to finish processing..."
    sleep 15

    # Stop Spark consumer
    kill $SPARK_PID 2>/dev/null || true
    echo "  ✅ Spark consumer stopped"

else
    echo "━━━ [Steps 2-4] SKIPPED (--skip-spark)"
fi

# ── Step 5: Train ML model ─────────────────────────────────────────────────────
echo ""
echo "━━━ [Step 5] Training ML Model (KMeans + Random Forest) ━━━━━━━"
python ml/train_model.py
echo "  ✅ Model trained and saved"

# ── Step 6: Evaluate + generate plots ────────────────────────────────────────
echo ""
echo "━━━ [Step 6] Evaluating Model + Generating Plots ━━━━━━━━━━━━━━"
python ml/evaluate_model.py
python visualization/plots.py
echo "  ✅ Evaluation complete. Plots saved to visualization/plots/"

# ── Step 7: Flask API ─────────────────────────────────────────────────────────
echo ""
echo "━━━ [Step 7] Starting Flask API ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
python api/app.py &
FLASK_PID=$!
echo "  Flask API PID: $FLASK_PID"
echo "  API URL: http://localhost:5000"
sleep 3

# ── Step 8: React Frontend ────────────────────────────────────────────────────
echo ""
echo "━━━ [Step 8] Starting React Dashboard ━━━━━━━━━━━━━━━━━━━━━━━━━"
cd frontend/traffic-dashboard
if [ ! -d "node_modules" ]; then
    echo "  Installing npm dependencies..."
    npm install
fi
npm start &
REACT_PID=$!
cd "$PROJECT_ROOT"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║          ✅ CityPulse Pipeline RUNNING           ║"
echo "║                                                  ║"
echo "║  Flask API  : http://localhost:5000              ║"
echo "║  Dashboard  : http://localhost:3000              ║"
echo "║                                                  ║"
echo "║  Press Ctrl+C to stop all services               ║"
echo "╚══════════════════════════════════════════════════╝"

# Keep running until Ctrl+C
trap "echo ''; echo 'Stopping...'; kill $FLASK_PID $REACT_PID 2>/dev/null; exit 0" SIGINT SIGTERM
wait
