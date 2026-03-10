"""
CityPulse - Flask API Routes
==============================
Exposes ML predictions and traffic statistics via REST API.

Endpoints:
  POST /predict              → Single-record congestion prediction
  POST /predict/batch        → Batch prediction (multiple records)
  GET  /traffic-stats        → Aggregated traffic statistics
  GET  /congestion-map       → Simulated congestion map data
  GET  /feature-importances  → RF feature importances
  GET  /health               → Health check
"""

import os
import json
import logging
import time
import random
from functools import wraps

import numpy as np
import pandas as pd
from flask import Blueprint, request, jsonify, abort

from api.model_loader import get_model

logger = logging.getLogger("CityPulse.Routes")
api    = Blueprint("api", __name__)

FEATURE_COLS = ["v_Vel", "v_Acc", "Space_Headway", "Time_Headway"]

# Simulated city/road names for the React dashboard (paper: 'simulated city and road names')
CITY_ROADS = [
    {"city": "Yaoundé",    "road": "Boulevard du 20 Mai",    "lat": 3.848,  "lng": 11.502},
    {"city": "Douala",     "road": "Boulevard de la Liberté","lat": 4.061,  "lng": 9.700},
    {"city": "Bafoussam",  "road": "Rue de l'Indépendance",  "lat": 5.478,  "lng": 10.417},
    {"city": "Garoua",     "road": "Avenue de la Republique","lat": 9.301,  "lng": 13.397},
    {"city": "Maroua",     "road": "Rue du Marché Central",  "lat": 10.591, "lng": 14.316},
    {"city": "Ngaoundéré", "road": "Avenue Ahmadou Ahidjo",  "lat": 7.321,  "lng": 13.584},
    {"city": "Bertoua",    "road": "Rue de la Paix",          "lat": 4.576,  "lng": 13.686},
    {"city": "Ebolowa",    "road": "Boulevard Central",       "lat": 2.900,  "lng": 11.150},
]

CONGESTION_COLORS = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}


# ─── Request Validation ────────────────────────────────────────────────────────
def validate_features(data: dict) -> tuple:
    """
    Validate that all required features are present and numeric.
    Returns (features_list, error_message_or_None)
    """
    missing = [f for f in FEATURE_COLS if f not in data]
    if missing:
        return None, f"Missing features: {missing}"

    try:
        features = [float(data[f]) for f in FEATURE_COLS]
    except (ValueError, TypeError) as e:
        return None, f"Invalid feature value: {e}"

    return features, None


# ─── Routes ───────────────────────────────────────────────────────────────────

@api.route("/health", methods=["GET"])
def health():
    """Health check — confirms model is loaded and API is running."""
    try:
        rf, encoder = get_model()
        return jsonify({
            "status":  "healthy",
            "model":   "RandomForest",
            "classes": list(encoder.classes_),
        })
    except Exception as e:
        return jsonify({"status": "unhealthy", "error": str(e)}), 503


@api.route("/predict", methods=["POST"])
def predict():
    """
    Single-record congestion prediction.

    Request body (JSON):
      {
        "v_Vel":         60.5,
        "v_Acc":         0.3,
        "Space_Headway": 25.0,
        "Time_Headway":  3.2
      }

    Response:
      {
        "congestion":       "Medium",
        "congestion_color": "#f39c12",
        "probabilities":    {"High": 0.05, "Low": 0.20, "Medium": 0.75},
        "features":         {...},
        "latency_ms":       1.2
      }
    """
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    features, err = validate_features(data)
    if err:
        return jsonify({"error": err}), 422

    start    = time.time()
    rf, enc  = get_model()
    X        = np.array(features, dtype=float).reshape(1, -1)

    pred_enc  = rf.predict(X)[0]
    label     = enc.inverse_transform([pred_enc])[0]
    proba     = rf.predict_proba(X)[0]
    proba_map = {cls: round(float(p), 4) for cls, p in zip(enc.classes_, proba)}

    return jsonify({
        "congestion":       label,
        "congestion_color": CONGESTION_COLORS.get(label, "#95a5a6"),
        "probabilities":    proba_map,
        "features": {
            "v_Vel":         features[0],
            "v_Acc":         features[1],
            "Space_Headway": features[2],
            "Time_Headway":  features[3],
        },
        "latency_ms": round((time.time() - start) * 1000, 2),
    })


@api.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction for multiple records.

    Request body: {"records": [{v_Vel, v_Acc, Space_Headway, Time_Headway}, ...]}
    """
    data = request.get_json(silent=True)
    if not data or "records" not in data:
        return jsonify({"error": "Expected {'records': [...]}"}), 400

    records = data["records"]
    if len(records) > 10_000:
        return jsonify({"error": "Max 10,000 records per batch"}), 413

    start    = time.time()
    rf, enc  = get_model()

    results  = []
    errors   = []

    feature_matrix = []
    valid_indices  = []

    for i, rec in enumerate(records):
        features, err = validate_features(rec)
        if err:
            errors.append({"index": i, "error": err})
        else:
            feature_matrix.append(features)
            valid_indices.append(i)

    if feature_matrix:
        X         = np.array(feature_matrix, dtype=float)
        preds     = enc.inverse_transform(rf.predict(X))
        probas    = rf.predict_proba(X)

        for j, (label, proba) in enumerate(zip(preds, probas)):
            proba_map = {cls: round(float(p), 4) for cls, p in zip(enc.classes_, proba)}
            results.append({
                "index":        valid_indices[j],
                "congestion":   label,
                "color":        CONGESTION_COLORS.get(label, "#95a5a6"),
                "probabilities": proba_map,
            })

    return jsonify({
        "predictions": results,
        "errors":      errors,
        "count":       len(results),
        "latency_ms":  round((time.time() - start) * 1000, 2),
    })


@api.route("/traffic-stats", methods=["GET"])
def traffic_stats():
    """
    Aggregated traffic statistics for the React dashboard.
    Returns real stats from the labeled dataset if available,
    otherwise generates plausible simulated values.
    """
    labeled_path = "data/processed/labeled_traffic.csv"

    if os.path.exists(labeled_path):
        try:
            df = pd.read_csv(labeled_path, nrows=100_000)
            dist = df["congestion_label"].value_counts().to_dict()
            return jsonify({
                "total_records":        int(len(df)),
                "congestion_distribution": dist,
                "avg_velocity":         round(float(df["v_Vel"].mean()), 2),
                "avg_space_headway":    round(float(df["Space_Headway"].mean()), 2),
                "avg_time_headway":     round(float(df["Time_Headway"].mean()), 2),
                "lanes":                int(df["Lane_ID"].nunique()),
                "sections":             int(df["Section_ID"].nunique()),
                "source":               "processed_data",
            })
        except Exception as e:
            logger.warning(f"Could not read labeled data: {e}")

    # Simulated stats (paper-consistent values)
    return jsonify({
        "total_records":        11_000_000,
        "congestion_distribution": {"Low": 4_400_000, "Medium": 3_850_000, "High": 2_750_000},
        "avg_velocity":         45.3,
        "avg_space_headway":    19.7,
        "avg_time_headway":     2.4,
        "lanes":                15,
        "sections":             20,
        "source":               "simulated",
    })


@api.route("/congestion-map", methods=["GET"])
def congestion_map():
    """
    Returns simulated road congestion data for map visualization.
    Paper mentions 'simulated city and road names' in Flask+React interface.
    """
    rf, enc = get_model()

    map_data = []
    for road in CITY_ROADS:
        # Simulate current traffic conditions for each road
        congestion_level = random.choice(["Low", "Medium", "High"])
        v_vel = {"Low": random.uniform(70, 110), "Medium": random.uniform(30, 60), "High": random.uniform(5, 25)}[congestion_level]
        features = [v_vel,
                    random.uniform(-2, 2),
                    random.uniform(5, 40),
                    random.uniform(0.5, 6)]
        X     = np.array(features).reshape(1, -1)
        pred  = enc.inverse_transform(rf.predict(X))[0]
        proba = rf.predict_proba(X)[0]

        map_data.append({
            "city":             road["city"],
            "road":             road["road"],
            "lat":              road["lat"],
            "lng":              road["lng"],
            "congestion":       pred,
            "congestion_color": CONGESTION_COLORS[pred],
            "v_Vel":            round(features[0], 1),
            "v_Acc":            round(features[1], 2),
            "Space_Headway":    round(features[2], 1),
            "Time_Headway":     round(features[3], 2),
            "confidence":       round(float(max(proba)), 3),
        })

    return jsonify({"roads": map_data, "count": len(map_data)})


@api.route("/feature-importances", methods=["GET"])
def feature_importances():
    """
    Returns the trained RF feature importances (paper Figure 4).
    """
    rf, _ = get_model()
    return jsonify({
        "features":    FEATURE_COLS,
        "importances": [round(float(x), 4) for x in rf.feature_importances_],
    })
