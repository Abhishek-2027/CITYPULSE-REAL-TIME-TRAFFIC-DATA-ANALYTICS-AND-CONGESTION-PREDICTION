"""
CityPulse - Kafka Producer Configuration
Loads all settings from configs/ and .env
"""

import os
import yaml
from dotenv import load_dotenv

load_dotenv()

# ─── Base Paths ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS_DIR = os.path.join(BASE_DIR, "configs")


def _load_yaml(filename: str) -> dict:
    path = os.path.join(CONFIGS_DIR, filename)
    with open(path, "r") as f:
        return yaml.safe_load(f)


# Load configs
_kafka_cfg = _load_yaml("kafka_config.yaml")["kafka"]
_system_cfg = _load_yaml("system_config.yaml")

# ─── Kafka Producer Settings ────────────────────────────────────────────────────
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TOPIC             = os.getenv("KAFKA_TOPIC", _kafka_cfg["topic"])
KAFKA_BATCH_SIZE        = int(os.getenv("KAFKA_BATCH_SIZE", _kafka_cfg["producer"]["batch_size"]))
KAFKA_COMPRESSION       = os.getenv("KAFKA_COMPRESSION_TYPE", _kafka_cfg["producer"]["compression_type"])
KAFKA_RETRIES           = _kafka_cfg["producer"]["retries"]
KAFKA_ACKS              = _kafka_cfg["producer"]["acks"]
KAFKA_LINGER_MS         = _kafka_cfg["producer"]["linger_ms"]
KAFKA_BUFFER_MEMORY     = _kafka_cfg["producer"]["buffer_memory"]

# ─── Data Settings ──────────────────────────────────────────────────────────────
RAW_DATA_PATH  = os.path.join(BASE_DIR, os.getenv("RAW_DATA_PATH", _system_cfg["data"]["raw_path"]))
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", _system_cfg["data"]["chunk_size"]))
TOTAL_RECORDS  = _system_cfg["data"]["total_records"]

# ─── Feature Columns ────────────────────────────────────────────────────────────
FEATURE_COLS   = _system_cfg["data"]["features"]
