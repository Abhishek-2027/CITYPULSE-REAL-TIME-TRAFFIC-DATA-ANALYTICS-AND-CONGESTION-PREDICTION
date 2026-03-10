"""
CityPulse - Model Loader (Singleton)
======================================
Loads the trained RandomForest + LabelEncoder once at startup
and reuses across all API requests (thread-safe lazy loading).
"""

import os
import pickle
import logging
import threading

logger  = logging.getLogger("CityPulse.ModelLoader")
_lock   = threading.Lock()
_model  = None
_encoder = None

MODEL_PATH   = os.getenv("MODEL_PATH",   "ml/saved_models/traffic_rf.pkl")
ENCODER_PATH = os.getenv("ENCODER_PATH", "ml/saved_models/label_encoder.pkl")


def get_model():
    """Return (rf_model, label_encoder) — loads on first call only."""
    global _model, _encoder
    if _model is None:
        with _lock:
            if _model is None:   # Double-checked locking
                if not os.path.exists(MODEL_PATH):
                    raise RuntimeError(
                        f"Model file not found: {MODEL_PATH}\n"
                        "Train the model first: python ml/train_model.py"
                    )
                logger.info(f"Loading model from {MODEL_PATH}...")
                with open(MODEL_PATH, "rb") as f:
                    _model = pickle.load(f)
                with open(ENCODER_PATH, "rb") as f:
                    _encoder = pickle.load(f)
                logger.info(
                    f"Model loaded. Classes: {list(_encoder.classes_)}"
                )
    return _model, _encoder
