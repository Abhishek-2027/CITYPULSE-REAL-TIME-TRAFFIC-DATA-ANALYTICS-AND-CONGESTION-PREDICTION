"""
CityPulse - Flask API Application
===================================
Serves ML predictions and traffic analytics via REST API.

Paper Section 3.1:
  'Flask + React Interface: The backend exposes ML predictions via Flask,
   while the frontend built in React displays road congestion levels
   with simulated city and road names.'

Run with:
  python api/app.py

Or via gunicorn (production):
  gunicorn -w 4 -b 0.0.0.0:5000 api.app:app
"""

import os
import sys
import logging

from flask import Flask, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()

# ─── Logging ────────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/api.log", mode="a"),
    ],
)
logger = logging.getLogger("CityPulse.API")


# ─── App Factory ────────────────────────────────────────────────────────────────
def create_app() -> Flask:
    app = Flask(__name__)

    # Allow CORS for React frontend (localhost:3000 default)
    CORS(app, resources={r"/api/*": {"origins": [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
    ]}})

    # Register blueprints
    from api.routes import api as api_blueprint
    app.register_blueprint(api_blueprint, url_prefix="/api")

    # Root route
    @app.route("/")
    def index():
        return jsonify({
            "project": "CityPulse",
            "version": "1.0.0",
            "endpoints": {
                "health":              "GET  /api/health",
                "predict":             "POST /api/predict",
                "predict_batch":       "POST /api/predict/batch",
                "traffic_stats":       "GET  /api/traffic-stats",
                "congestion_map":      "GET  /api/congestion-map",
                "feature_importances": "GET  /api/feature-importances",
            }
        })

    # Global error handlers
    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(500)
    def internal_error(e):
        return jsonify({"error": "Internal server error", "detail": str(e)}), 500

    # Warm up model on startup
    with app.app_context():
        try:
            from api.model_loader import get_model
            get_model()
            logger.info("Model loaded and warm.")
        except RuntimeError as e:
            logger.warning(f"Model not yet available: {e}")
            logger.warning("Train the model first: python ml/train_model.py")

    return app


# ─── Entry Point ─────────────────────────────────────────────────────────────────
app = create_app()

if __name__ == "__main__":
    host  = os.getenv("FLASK_HOST", "0.0.0.0")
    port  = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    logger.info("=" * 60)
    logger.info("CityPulse Flask API Starting")
    logger.info(f"  Host  : {host}")
    logger.info(f"  Port  : {port}")
    logger.info(f"  Debug : {debug}")
    logger.info(f"  Docs  : http://{host}:{port}/")
    logger.info("=" * 60)

    app.run(host=host, port=port, debug=debug)
