"""
CityPulse - Random Forest Classifier
=====================================
Trains and persists a Random Forest model for traffic congestion prediction.

Paper Section 3.3:
  Features: v_Vel, v_Acc, Space_Headway, Time_Headway
  Labels:   Congestion level (generated via KMeans)
  Model:    Random Forest with n_estimators = 100
  Eval:     Accuracy and Macro F1-score

Paper Section 6.1 (Feature Importance):
  v_Vel contributes >50% to predictions — most important feature.
  Followed by Time_Headway, v_Acc, Space_Headway.

Paper Section 6.2 (Classification Metrics):
  Macro-averaged scores above 0.96 across all three congestion classes.
"""

import os
import sys
import logging
import time
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("CityPulse.RandomForest")

# ─── Configuration ───────────────────────────────────────────────────────────────
FEATURE_COLS        = ["v_Vel", "v_Acc", "Space_Headway", "Time_Headway"]
LABEL_COL           = "congestion_label"
N_ESTIMATORS        = 100          # Exact value from paper
TEST_SIZE           = 0.2
RANDOM_STATE        = 42
MODEL_DIR           = os.path.join(os.path.dirname(__file__), "saved_models")
MODEL_PATH          = os.path.join(MODEL_DIR, "traffic_rf.pkl")
ENCODER_PATH        = os.path.join(MODEL_DIR, "label_encoder.pkl")
LABELED_DATA_PATH   = "data/processed/labeled_traffic.csv"
TRAINING_SAMPLE     = 2_000_000   # Use 2M rows for training (memory-efficient)
CHUNK_SIZE          = 500_000


def load_training_data(path: str, n_rows: int) -> pd.DataFrame:
    """
    Load training data from labeled CSV.
    Samples n_rows for memory-efficient training.
    """
    logger.info(f"Loading {n_rows:,} training records from {path}...")
    chunks = []
    count  = 0

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
        chunks.append(chunk)
        count += len(chunk)
        if count >= n_rows:
            break

    df = pd.concat(chunks, ignore_index=True).head(n_rows)
    logger.info(f"Loaded {len(df):,} records.")
    return df


def prepare_features(df: pd.DataFrame, encoder: LabelEncoder = None) -> tuple:
    """
    Prepare X (features) and y (encoded labels) for training.
    """
    X = df[FEATURE_COLS].fillna(0.0).values

    if encoder is None:
        encoder = LabelEncoder()
        y = encoder.fit_transform(df[LABEL_COL].values)
    else:
        y = encoder.transform(df[LABEL_COL].values)

    return X, y, encoder


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """
    Train Random Forest with paper-specified hyperparameters.

    Paper: n_estimators=100, features=[v_Vel, v_Acc, Space_Headway, Time_Headway]
    """
    logger.info(f"Training RandomForest (n_estimators={N_ESTIMATORS})...")
    logger.info(f"  Training samples : {len(X_train):,}")

    start = time.time()

    rf = RandomForestClassifier(
        n_estimators  = N_ESTIMATORS,
        random_state  = RANDOM_STATE,
        n_jobs        = -1,           # Use all CPU cores
        class_weight  = "balanced",   # Handle any class imbalance
        max_features  = "sqrt",       # Standard RF setting
        min_samples_leaf = 2,
        verbose       = 1,
    )
    rf.fit(X_train, y_train)

    elapsed = time.time() - start
    logger.info(f"Training complete in {elapsed:.1f}s")
    return rf


def evaluate_model(
    rf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    encoder: LabelEncoder,
) -> dict:
    """
    Evaluate model on test set and log metrics.
    Target: accuracy > 0.95, macro F1 > 0.96 (paper Section 6.2)
    """
    logger.info("Evaluating model...")
    y_pred = rf.predict(X_test)

    accuracy  = accuracy_score(y_test, y_pred)
    macro_f1  = f1_score(y_test, y_pred, average="macro")
    class_labels = encoder.classes_

    logger.info("=" * 60)
    logger.info("MODEL EVALUATION RESULTS")
    logger.info(f"  Accuracy        : {accuracy:.4f}  (paper target: >0.95)")
    logger.info(f"  Macro F1-Score  : {macro_f1:.4f}  (paper target: >0.96)")
    logger.info("")
    logger.info("Classification Report:")
    logger.info(classification_report(y_test, y_pred, target_names=class_labels))
    logger.info("=" * 60)

    # Feature Importance (paper Section 6.1: v_Vel should be >50%)
    importances = rf.feature_importances_
    logger.info("Feature Importances:")
    for feat, imp in zip(FEATURE_COLS, importances):
        bar = "█" * int(imp * 40)
        logger.info(f"  {feat:>15s}: {imp:.4f}  {bar}")
    logger.info("")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    logger.info(f"Confusion Matrix:\n{cm}")

    return {
        "accuracy":   accuracy,
        "macro_f1":   macro_f1,
        "importances": dict(zip(FEATURE_COLS, importances.tolist())),
        "confusion_matrix": cm.tolist(),
        "classes":    class_labels.tolist(),
    }


def evaluate_over_batches(
    rf:      RandomForestClassifier,
    encoder: LabelEncoder,
    path:    str,
    n_batches: int = 20,
) -> dict:
    """
    Evaluate model over 20 sequential batches to assess stability.

    Paper Section 6.3:
    'The model was evaluated over 20 sequential data batches.
     Accuracy and macro F1-score consistently remained above 0.95'
    """
    logger.info(f"Evaluating stability over {n_batches} sequential batches...")
    batch_size    = 5_000
    accuracies    = []
    f1_scores_    = []
    batch_reader  = pd.read_csv(path, chunksize=batch_size)

    for i, batch in enumerate(batch_reader):
        if i >= n_batches:
            break

        batch = batch.dropna(subset=[LABEL_COL])
        if len(batch) < 10:
            continue

        X, y, _ = prepare_features(batch, encoder)
        y_pred  = rf.predict(X)

        acc  = accuracy_score(y, y_pred)
        f1   = f1_score(y, y_pred, average="macro", zero_division=0)
        accuracies.append(acc)
        f1_scores_.append(f1)

        logger.info(
            f"  Batch {i+1:2d}: accuracy={acc:.4f}, macro_f1={f1:.4f}"
            + (" ← [dip detected]" if acc < 0.90 else "")
        )

    avg_acc = np.mean(accuracies)
    avg_f1  = np.mean(f1_scores_)
    logger.info(f"  Average accuracy : {avg_acc:.4f}")
    logger.info(f"  Average macro F1 : {avg_f1:.4f}")

    return {
        "batch_accuracies": accuracies,
        "batch_f1_scores":  f1_scores_,
        "avg_accuracy":     avg_acc,
        "avg_macro_f1":     avg_f1,
    }


def save_model(rf: RandomForestClassifier, encoder: LabelEncoder) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_PATH,   "wb") as f:
        pickle.dump(rf, f)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(encoder, f)
    logger.info(f"Model saved      : {MODEL_PATH}")
    logger.info(f"Label encoder    : {ENCODER_PATH}")


def load_model() -> tuple:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run train_model.py first.")
    with open(MODEL_PATH,   "rb") as f:
        rf = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f:
        encoder = pickle.load(f)
    return rf, encoder


def predict(features: list) -> str:
    """
    Predict congestion level for a single record.

    Args:
        features: [v_Vel, v_Acc, Space_Headway, Time_Headway]

    Returns:
        'Low', 'Medium', or 'High'
    """
    rf, encoder = load_model()
    X           = np.array(features, dtype=float).reshape(1, -1)
    pred_enc    = rf.predict(X)[0]
    return encoder.inverse_transform([pred_enc])[0]


def predict_batch(df: pd.DataFrame) -> pd.Series:
    """
    Predict congestion levels for a DataFrame.
    """
    rf, encoder  = load_model()
    X            = df[FEATURE_COLS].fillna(0.0).values
    predictions  = rf.predict(X)
    return pd.Series(encoder.inverse_transform(predictions), index=df.index)


if __name__ == "__main__":
    # Quick test
    logger.info("Testing model load and predict...")
    try:
        result = predict([60.0, 0.5, 25.0, 3.0])
        logger.info(f"Test prediction (v_Vel=60): {result}")
    except FileNotFoundError:
        logger.info("Model not yet trained. Run train_model.py first.")
