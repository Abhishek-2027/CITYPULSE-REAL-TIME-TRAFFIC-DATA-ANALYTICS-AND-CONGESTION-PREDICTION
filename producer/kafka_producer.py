"""
CityPulse - Kafka Producer
==========================
Reads raw traffic CSV, converts records to JSON and streams to Kafka topic
in batches of 500 with Snappy compression and retry logic.

Paper Section 3.2:
  - Kafka producer sends data in batches of 500
  - Includes retry logic, message flushing, Snappy compression
  - Enables better control over flow and resource utilization
"""

import json
import logging
import time
import sys
import os

import pandas as pd
from kafka import KafkaProducer
from kafka.errors import KafkaError

# Add parent dir to path so config imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from producer.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC,
    KAFKA_BATCH_SIZE,
    KAFKA_COMPRESSION,
    KAFKA_RETRIES,
    KAFKA_ACKS,
    KAFKA_LINGER_MS,
    KAFKA_BUFFER_MEMORY,
    RAW_DATA_PATH,
    CHUNK_SIZE,
    TOTAL_RECORDS,
)

# ─── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/producer.log", mode="a"),
    ],
)
logger = logging.getLogger("CityPulse.Producer")

os.makedirs("logs", exist_ok=True)


# ─── Producer Factory ────────────────────────────────────────────────────────────
def create_producer() -> KafkaProducer:
    """
    Create and return a configured KafkaProducer.
    Uses Snappy compression as specified in the paper for I/O optimization.
    """
    logger.info(f"Connecting to Kafka at {KAFKA_BOOTSTRAP_SERVERS}")
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        compression_type=KAFKA_COMPRESSION,          # snappy - paper requirement
        acks=KAFKA_ACKS,
        retries=KAFKA_RETRIES,
        linger_ms=KAFKA_LINGER_MS,
        buffer_memory=KAFKA_BUFFER_MEMORY,
        request_timeout_ms=30000,
        max_block_ms=60000,
    )
    logger.info("Kafka producer created successfully.")
    return producer


# ─── Delivery Callbacks ─────────────────────────────────────────────────────────
def on_send_success(record_metadata):
    pass  # Silent on success to avoid log spam at scale


def on_send_error(exc):
    logger.error(f"Message delivery failed: {exc}")


# ─── Core Streaming Logic ────────────────────────────────────────────────────────
def stream_csv_to_kafka(csv_path: str, producer: KafkaProducer) -> None:
    """
    Stream traffic CSV file to Kafka in batches of 500 records.

    Implements chunked ingestion strategy from paper Section 5.3:
    'Streaming data in batches of 500,000 records reduced memory pressure
    and improved throughput consistency.'

    For the Kafka send level, paper batches at 500 records per send call.
    For file reading, we chunk at CHUNK_SIZE (500K) to manage RAM.
    """
    if not os.path.exists(csv_path):
        logger.error(f"Data file not found: {csv_path}")
        logger.info("Run data/generate_traffic_data.py first to create the dataset.")
        sys.exit(1)

    logger.info(f"Starting streaming from: {csv_path}")
    logger.info(f"Kafka topic: {KAFKA_TOPIC} | Batch size: {KAFKA_BATCH_SIZE}")

    total_sent      = 0
    total_errors    = 0
    batch_count     = 0
    start_time      = time.time()

    # Read in large file chunks to avoid loading 11M rows into RAM at once
    chunk_reader = pd.read_csv(csv_path, chunksize=CHUNK_SIZE)

    for chunk_idx, chunk in enumerate(chunk_reader):
        logger.info(f"Processing file chunk {chunk_idx + 1} ({len(chunk):,} rows)...")

        # Convert chunk to list of dicts for serialization
        records = chunk.to_dict(orient="records")

        # Send in Kafka batches of 500 (paper spec)
        for batch_start in range(0, len(records), KAFKA_BATCH_SIZE):
            batch = records[batch_start : batch_start + KAFKA_BATCH_SIZE]

            for record in batch:
                # Sanitize NaN values before JSON serialization
                clean_record = {
                    k: (None if pd.isna(v) else v)
                    for k, v in record.items()
                }
                try:
                    producer.send(
                        KAFKA_TOPIC,
                        value=clean_record
                    ).add_callback(on_send_success).add_errback(on_send_error)
                    total_sent += 1
                except KafkaError as e:
                    logger.error(f"Send error: {e}")
                    total_errors += 1

            batch_count += 1

            # Flush after every batch to ensure delivery (paper: message flushing)
            producer.flush()

            # Progress logging every 100 batches
            if batch_count % 100 == 0:
                elapsed    = time.time() - start_time
                rate       = total_sent / elapsed if elapsed > 0 else 0
                logger.info(
                    f"Batches sent: {batch_count:,} | "
                    f"Records: {total_sent:,} | "
                    f"Rate: {rate * 60:,.0f} records/min | "
                    f"Errors: {total_errors}"
                )

    # Final flush to ensure all messages are delivered
    producer.flush()

    elapsed  = time.time() - start_time
    rate_min = (total_sent / elapsed) * 60 if elapsed > 0 else 0

    logger.info("=" * 60)
    logger.info("PRODUCER COMPLETE")
    logger.info(f"  Total records sent : {total_sent:,}")
    logger.info(f"  Total batches      : {batch_count:,}")
    logger.info(f"  Total errors       : {total_errors}")
    logger.info(f"  Elapsed time       : {elapsed:.1f}s")
    logger.info(f"  Throughput         : {rate_min:,.0f} records/min")
    logger.info("=" * 60)


# ─── Entry Point ─────────────────────────────────────────────────────────────────
def main():
    logger.info("CityPulse Kafka Producer Starting...")
    producer = create_producer()

    try:
        stream_csv_to_kafka(RAW_DATA_PATH, producer)
    except KeyboardInterrupt:
        logger.info("Producer interrupted by user.")
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)
    finally:
        producer.close()
        logger.info("Kafka producer closed.")


if __name__ == "__main__":
    main()
