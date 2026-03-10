"""
CityPulse - KMeans Congestion Label Generation
===============================================
Applies unsupervised KMeans (k=3) to generate congestion labels
on the full processed dataset before Random Forest training.

Paper Section 3.3:
  'Labels: Congestion level (generated via KMeans)'
  'Model: Random Forest with n_estimators = 100'

KMeans clusters are mapped to:
  Low    → high velocity, large headways
  Medium → moderate velocity and headways
  High   → low velocity, small headways (stop-and-go)
"""

import os
import sys
import logging
import time
import pickle

import pandas as pd
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("CityPulse.KMeans")

# ─── Configuration ───────────────────────────────────────────────────────────────
FEATURE_COLS          = ["v_Vel", "v_Acc", "Space_Headway", "Time_Headway"]
K                     = 3
RANDOM_STATE          = 42
BATCH_SIZE_KMEANS     = 500_000   # MiniBatchKMeans batch size for large data
MODEL_DIR             = os.path.join(os.path.dirname(__file__), "saved_models")
KMEANS_MODEL_PATH     = os.path.join(MODEL_DIR, "kmeans_sklearn.pkl")
SCALER_PATH           = os.path.join(MODEL_DIR, "kmeans_scaler.pkl")
PROCESSED_DATA_PATH   = "data/processed/processed_traffic.csv"
LABELED_DATA_PATH     = "data/processed/labeled_traffic.csv"
CHUNK_SIZE            = 500_000


def load_or_train_kmeans(sample_df: pd.DataFrame) -> tuple:
    """
    Load existing KMeans model or train a new one on a sample.

    Uses MiniBatchKMeans for scalability with 11M records.
    StandardScaler applied before clustering (KMeans is distance-based).
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(KMEANS_MODEL_PATH) and os.path.exists(SCALER_PATH):
        logger.info("Loading existing KMeans model and scaler...")
        with open(KMEANS_MODEL_PATH, "rb") as f:
            kmeans = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        return kmeans, scaler

    logger.info(f"Training MiniBatchKMeans (k={K}) on {len(sample_df):,} samples...")
    start = time.time()

    X      = sample_df[FEATURE_COLS].fillna(0.0).values
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    kmeans = MiniBatchKMeans(
        n_clusters=K,
        batch_size=BATCH_SIZE_KMEANS,
        random_state=RANDOM_STATE,
        n_init=10,
        max_iter=100,
        verbose=0,
    )
    kmeans.fit(X_sc)

    elapsed = time.time() - start
    logger.info(f"KMeans trained in {elapsed:.1f}s")

    # Log cluster centers (unscaled for interpretability)
    centers_scaled   = kmeans.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled)
    for i, c in enumerate(centers_original):
        logger.info(
            f"  Cluster {i}: v_Vel={c[0]:.1f}, v_Acc={c[1]:.2f}, "
            f"Space_Headway={c[2]:.1f}, Time_Headway={c[3]:.2f}"
        )

    with open(KMEANS_MODEL_PATH, "wb") as f:
        pickle.dump(kmeans, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    logger.info(f"KMeans model saved to {KMEANS_MODEL_PATH}")
    return kmeans, scaler


def build_cluster_label_mapping(kmeans: MiniBatchKMeans, scaler: StandardScaler) -> dict:
    """
    Map cluster IDs to congestion labels based on velocity centroid.
    Highest velocity → Low congestion, lowest → High congestion.
    """
    centers_scaled   = kmeans.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled)
    # v_Vel is feature index 0
    vel_sorted       = sorted(range(K), key=lambda i: centers_original[i][0], reverse=True)
    mapping          = {vel_sorted[0]: "Low", vel_sorted[1]: "Medium", vel_sorted[2]: "High"}
    logger.info(f"Cluster → Label mapping: {mapping}")
    return mapping


def apply_labels_to_dataset(
    input_path:  str,
    output_path: str,
    kmeans:      MiniBatchKMeans,
    scaler:      StandardScaler,
    label_map:   dict,
) -> None:
    """
    Apply KMeans labels to the full 11M-record dataset in chunks.
    """
    logger.info(f"Applying labels to full dataset: {input_path}")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    total    = 0
    first    = True
    start    = time.time()

    for chunk in pd.read_csv(input_path, chunksize=CHUNK_SIZE):
        # Preprocess
        chunk["v_Vel"]         = chunk["v_Vel"].fillna(0.0)
        chunk["v_Acc"]         = chunk["v_Acc"].fillna(0.0)
        chunk["Space_Headway"] = chunk["Space_Headway"].fillna(0.0)
        chunk["Time_Headway"]  = chunk["Time_Headway"].fillna(0.0)
        chunk["Lane_ID"]       = chunk["Lane_ID"].fillna(-1)
        chunk["Section_ID"]    = chunk["Section_ID"].fillna(-1)

        X       = chunk[FEATURE_COLS].values
        X_sc    = scaler.transform(X)
        clusters = kmeans.predict(X_sc)

        chunk["cluster"]           = clusters
        chunk["congestion_label"]  = [label_map[c] for c in clusters]
        chunk["congestion_numeric"] = chunk["cluster"]  # Numeric label for RF

        # Write
        mode = "w" if first else "a"
        chunk.to_csv(output_path, mode=mode, header=first, index=False)
        first  = False
        total += len(chunk)

        elapsed = time.time() - start
        logger.info(f"  Labeled {total:>11,} records | elapsed={elapsed:.1f}s")

    logger.info(f"Labeling complete. Output: {output_path}")

    # ── Print label distribution (should match paper Figure 2) ───────────────
    sample = pd.read_csv(output_path, usecols=["congestion_label"], nrows=100_000)
    dist   = sample["congestion_label"].value_counts(normalize=True) * 100
    logger.info("Label distribution (sample):")
    for label, pct in dist.items():
        logger.info(f"  {label:6s}: {pct:.1f}%")


def run_kmeans_labeling() -> None:
    """
    Full KMeans labeling pipeline:
    1. Load sample from processed data
    2. Train/load KMeans
    3. Apply labels to full dataset
    """
    logger.info("=" * 60)
    logger.info("CityPulse KMeans Labeling Pipeline")
    logger.info("=" * 60)

    if not os.path.exists(PROCESSED_DATA_PATH):
        logger.error(
            f"Processed data not found: {PROCESSED_DATA_PATH}\n"
            "Run the Spark streaming consumer first, or generate data and run:\n"
            "  python data/generate_traffic_data.py"
        )
        sys.exit(1)

    # Load a 1M sample for KMeans training (enough to find good centroids)
    logger.info("Loading 1M-record sample for KMeans training...")
    sample = pd.read_csv(PROCESSED_DATA_PATH, nrows=1_000_000)
    logger.info(f"Sample loaded: {len(sample):,} rows")

    kmeans, scaler = load_or_train_kmeans(sample)
    label_map      = build_cluster_label_mapping(kmeans, scaler)

    apply_labels_to_dataset(
        input_path  = PROCESSED_DATA_PATH,
        output_path = LABELED_DATA_PATH,
        kmeans      = kmeans,
        scaler      = scaler,
        label_map   = label_map,
    )

    logger.info("=" * 60)
    logger.info("KMeans labeling complete.")
    logger.info(f"Labeled data: {LABELED_DATA_PATH}")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_kmeans_labeling()
