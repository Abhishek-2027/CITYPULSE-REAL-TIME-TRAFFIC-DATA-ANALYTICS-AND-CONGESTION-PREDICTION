"""
CityPulse - Model Training Orchestrator
========================================
Runs the full ML training pipeline:
  1. KMeans labeling (if labeled data doesn't exist)
  2. Random Forest training
  3. Full evaluation (accuracy, macro F1, batch stability, confusion matrix)
  4. Save model + encoder

Run with: python ml/train_model.py
"""

import os
import sys
import logging
import json
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.kmeans_labeling import run_kmeans_labeling, LABELED_DATA_PATH
from ml.random_forest_model import (
    load_training_data, prepare_features, train_random_forest,
    evaluate_model, evaluate_over_batches, save_model,
    TRAINING_SAMPLE, TEST_SIZE, RANDOM_STATE
)
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/training.log", mode="w"),
    ],
)
logger = logging.getLogger("CityPulse.Training")
os.makedirs("logs", exist_ok=True)


def main():
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("CITYPULSE ML TRAINING PIPELINE")
    logger.info("=" * 70)

    # ── Step 1: Ensure labeled data exists ────────────────────────────────────
    if not os.path.exists(LABELED_DATA_PATH):
        logger.info("Labeled data not found. Running KMeans labeling first...")
        run_kmeans_labeling()
    else:
        logger.info(f"Using existing labeled data: {LABELED_DATA_PATH}")

    # ── Step 2: Load training data ────────────────────────────────────────────
    df      = load_training_data(LABELED_DATA_PATH, n_rows=TRAINING_SAMPLE)
    df      = df.dropna(subset=["congestion_label"])
    logger.info(f"Label distribution:\n{df['congestion_label'].value_counts()}")

    # ── Step 3: Prepare features ──────────────────────────────────────────────
    X, y, encoder = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = TEST_SIZE,
        random_state = RANDOM_STATE,
        stratify     = y,
    )
    logger.info(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")

    # ── Step 4: Train Random Forest ───────────────────────────────────────────
    rf = train_random_forest(X_train, y_train)

    # ── Step 5: Evaluate ─────────────────────────────────────────────────────
    metrics = evaluate_model(rf, X_test, y_test, encoder)

    # ── Step 6: Batch stability evaluation (paper Section 6.3: 20 batches) ───
    batch_metrics = evaluate_over_batches(rf, encoder, LABELED_DATA_PATH, n_batches=20)

    # ── Step 7: Save model ─────────────────────────────────────────────────────
    save_model(rf, encoder)

    # ── Step 8: Save metrics report ───────────────────────────────────────────
    report = {
        "accuracy":         metrics["accuracy"],
        "macro_f1":         metrics["macro_f1"],
        "feature_importances": metrics["importances"],
        "confusion_matrix": metrics["confusion_matrix"],
        "classes":          metrics["classes"],
        "batch_stability":  {
            "avg_accuracy": batch_metrics["avg_accuracy"],
            "avg_macro_f1": batch_metrics["avg_macro_f1"],
            "batch_accuracies": batch_metrics["batch_accuracies"],
            "batch_f1_scores":  batch_metrics["batch_f1_scores"],
        },
    }

    os.makedirs("ml/saved_models", exist_ok=True)
    with open("ml/saved_models/evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)

    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info(f"  Accuracy       : {metrics['accuracy']:.4f}")
    logger.info(f"  Macro F1-Score : {metrics['macro_f1']:.4f}")
    logger.info(f"  Batch Avg F1   : {batch_metrics['avg_macro_f1']:.4f}")
    logger.info(f"  Total time     : {elapsed:.1f}s")
    logger.info(f"  Report saved   : ml/saved_models/evaluation_report.json")
    logger.info("=" * 70)

    # Warn if below paper targets
    if metrics["accuracy"] < 0.95:
        logger.warning(f"Accuracy {metrics['accuracy']:.4f} below paper target 0.95")
    if metrics["macro_f1"] < 0.96:
        logger.warning(f"Macro F1 {metrics['macro_f1']:.4f} below paper target 0.96")


if __name__ == "__main__":
    main()
