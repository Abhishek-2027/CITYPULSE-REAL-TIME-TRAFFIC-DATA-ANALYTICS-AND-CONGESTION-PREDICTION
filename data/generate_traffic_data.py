"""
CityPulse - Synthetic Traffic Dataset Generator
================================================
Generates 11 million synthetic traffic records simulating urban vehicle telemetry.

Paper Section 3:
  'The system simulates the ingestion of 11 million traffic-related records
   representing urban phenomena such as vehicle congestion, GPS coordinates,
   and weather conditions.'

Features generated:
  - v_Vel         : Vehicle velocity (km/h)          → most important (>50% importance)
  - v_Acc         : Vehicle acceleration (m/s²)
  - Space_Headway : Distance to vehicle ahead (m)
  - Time_Headway  : Time gap to vehicle ahead (s)
  - Lane_ID       : Lane identifier
  - Section_ID    : Road section identifier

The data is designed to produce 3 natural congestion clusters when
KMeans (k=3) is applied - matching paper figures 2 and 3.
"""

import os
import sys
import time
import logging

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("CityPulse.DataGenerator")

# ─── Configuration ───────────────────────────────────────────────────────────────
TOTAL_RECORDS   = 11_000_000
CHUNK_SIZE      = 500_000           # Write in 500K chunks to avoid RAM spikes
OUTPUT_DIR      = os.path.join(os.path.dirname(__file__), "raw")
OUTPUT_FILE     = os.path.join(OUTPUT_DIR, "traffic_data.csv")
RANDOM_SEED     = 42

# Lane and section IDs matching paper Figure 3 (lanes 0-12, 31, 101, 1001, 9999)
LANE_IDS        = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 31, 101, 1001, 9999]
SECTION_IDS     = list(range(1, 21))   # 20 road sections

# Congestion mode probabilities (Low ~40%, Medium ~35%, High ~25% - matches Figure 2)
CONGESTION_PROBS = [0.40, 0.35, 0.25]


def generate_chunk(n_rows: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Generate one chunk of synthetic traffic records.

    Three traffic modes are mixed to create natural KMeans clusters:
      Mode 0 (Low congestion)    : high velocity, low headway variation
      Mode 1 (Medium congestion) : moderate velocity, moderate headways
      Mode 2 (High congestion)   : low velocity, short headways, negative acceleration
    """
    # Assign each row a congestion mode
    modes = rng.choice([0, 1, 2], size=n_rows, p=CONGESTION_PROBS)

    v_vel         = np.empty(n_rows)
    v_acc         = np.empty(n_rows)
    space_headway = np.empty(n_rows)
    time_headway  = np.empty(n_rows)

    # ── Mode 0: Low congestion (free flow) ──────────────────────────────────────
    m0 = modes == 0
    n0 = m0.sum()
    v_vel[m0]         = rng.normal(loc=80.0,  scale=12.0, size=n0).clip(50, 120)
    v_acc[m0]         = rng.normal(loc=0.2,   scale=0.5,  size=n0).clip(-2, 3)
    space_headway[m0] = rng.normal(loc=35.0,  scale=8.0,  size=n0).clip(15, 80)
    time_headway[m0]  = rng.normal(loc=4.0,   scale=1.0,  size=n0).clip(1.5, 10)

    # ── Mode 1: Medium congestion ─────────────────────────────────────────────
    m1 = modes == 1
    n1 = m1.sum()
    v_vel[m1]         = rng.normal(loc=45.0,  scale=10.0, size=n1).clip(20, 70)
    v_acc[m1]         = rng.normal(loc=-0.1,  scale=0.8,  size=n1).clip(-3, 2)
    space_headway[m1] = rng.normal(loc=18.0,  scale=5.0,  size=n1).clip(5, 40)
    time_headway[m1]  = rng.normal(loc=2.0,   scale=0.6,  size=n1).clip(0.5, 5)

    # ── Mode 2: High congestion (stop-and-go) ────────────────────────────────
    m2 = modes == 2
    n2 = m2.sum()
    v_vel[m2]         = rng.normal(loc=12.0,  scale=6.0,  size=n2).clip(0, 30)
    v_acc[m2]         = rng.normal(loc=-0.8,  scale=0.6,  size=n2).clip(-4, 0.5)
    space_headway[m2] = rng.normal(loc=5.0,   scale=2.0,  size=n2).clip(0.5, 15)
    time_headway[m2]  = rng.normal(loc=0.6,   scale=0.3,  size=n2).clip(0.1, 2)

    # ── Categorical features ─────────────────────────────────────────────────
    lane_ids    = rng.choice(LANE_IDS,    size=n_rows)
    section_ids = rng.choice(SECTION_IDS, size=n_rows)

    # ── Introduce ~2% missing values (realistic) ────────────────────────────
    na_mask_vel = rng.random(n_rows) < 0.01
    na_mask_acc = rng.random(n_rows) < 0.01
    na_mask_sh  = rng.random(n_rows) < 0.01
    na_mask_th  = rng.random(n_rows) < 0.01
    na_mask_lan = rng.random(n_rows) < 0.02
    na_mask_sec = rng.random(n_rows) < 0.02

    v_vel_out         = np.where(na_mask_vel, np.nan, v_vel)
    v_acc_out         = np.where(na_mask_acc, np.nan, v_acc)
    space_headway_out = np.where(na_mask_sh,  np.nan, space_headway)
    time_headway_out  = np.where(na_mask_th,  np.nan, time_headway)
    lane_ids_out      = np.where(na_mask_lan, np.nan, lane_ids.astype(float))
    section_ids_out   = np.where(na_mask_sec, np.nan, section_ids.astype(float))

    return pd.DataFrame({
        "v_Vel":         v_vel_out,
        "v_Acc":         v_acc_out,
        "Space_Headway": space_headway_out,
        "Time_Headway":  time_headway_out,
        "Lane_ID":       lane_ids_out,
        "Section_ID":    section_ids_out,
    })


def generate_dataset() -> None:
    """
    Generate full 11 million record dataset, writing in chunks to CSV.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    logger.info("=" * 60)
    logger.info("CityPulse Synthetic Data Generator")
    logger.info(f"  Total records : {TOTAL_RECORDS:,}")
    logger.info(f"  Chunk size    : {CHUNK_SIZE:,}")
    logger.info(f"  Output path   : {OUTPUT_FILE}")
    logger.info("=" * 60)

    start_time   = time.time()
    records_done = 0
    first_chunk  = True

    while records_done < TOTAL_RECORDS:
        chunk_n = min(CHUNK_SIZE, TOTAL_RECORDS - records_done)
        chunk   = generate_chunk(chunk_n, rng)

        # Write header only on first chunk; append for rest
        mode = "w" if first_chunk else "a"
        chunk.to_csv(OUTPUT_FILE, mode=mode, header=first_chunk, index=False)
        first_chunk   = False
        records_done += chunk_n

        elapsed = time.time() - start_time
        pct     = records_done / TOTAL_RECORDS * 100
        logger.info(
            f"  Progress: {records_done:>11,} / {TOTAL_RECORDS:,} "
            f"({pct:5.1f}%) | Elapsed: {elapsed:.1f}s"
        )

    elapsed = time.time() - start_time
    size_mb = os.path.getsize(OUTPUT_FILE) / (1024 ** 2)

    logger.info("=" * 60)
    logger.info("GENERATION COMPLETE")
    logger.info(f"  Records written : {records_done:,}")
    logger.info(f"  File size       : {size_mb:.1f} MB")
    logger.info(f"  Time elapsed    : {elapsed:.1f}s")
    logger.info(f"  Output          : {OUTPUT_FILE}")
    logger.info("=" * 60)


if __name__ == "__main__":
    generate_dataset()
