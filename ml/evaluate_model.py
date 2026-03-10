"""
CityPulse - Model Evaluation
==============================
Generates all evaluation plots matching the paper:
  - Figure 4: Feature Importances
  - Figure 5: Classification Report per Cluster (Precision, Recall, F1)
  - Figure 6: Accuracy and F1 Over Sequential Batches
  - Figure 7: Combined Confusion Matrix

Run with: python ml/evaluate_model.py
"""

import os
import sys
import json
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.random_forest_model import (
    load_model, load_training_data, prepare_features,
    FEATURE_COLS, LABELED_DATA_PATH, TRAINING_SAMPLE, TEST_SIZE, RANDOM_STATE
)
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")
logger = logging.getLogger("CityPulse.Evaluate")

PLOTS_DIR = "visualization/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# Paper-style colors
COLORS = {
    "Low":    "#2ecc71",
    "Medium": "#3498db",
    "High":   "#e74c3c",
}
CLUSTER_COLORS = ["#e74c3c", "#3498db", "#2ecc71"]   # Cluster 0,1,2


def plot_feature_importances(rf, save_path: str) -> None:
    """
    Figure 4: Average Feature Importances from Random Forest Classifier.
    v_Vel should dominate at >50% (paper Section 6.1).
    """
    importances = rf.feature_importances_
    colors      = ["#e74c3c" if imp == importances.max() else "#bdc3c7"
                   for imp in importances]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(FEATURE_COLS, importances, color=colors, edgecolor="white", width=0.5)

    ax.set_xlabel("Feature", fontsize=12)
    ax.set_ylabel("Importance Score", fontsize=12)
    ax.set_title("Average Feature Importances (Random Forest)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(importances) * 1.2)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    for bar, imp in zip(bars, importances):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{imp:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Figure 4 saved: {save_path}")


def plot_classification_report_per_cluster(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list,
    save_path: str,
) -> None:
    """
    Figure 5: Precision, Recall, F1-Score per cluster (paper Section 6.2).
    Target: all scores > 0.96.
    """
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)

    n_clusters   = len(classes)
    metrics_list = ["precision", "recall", "f1-score"]
    x            = np.arange(n_clusters)
    width        = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, metric in enumerate(metrics_list):
        vals = [report[cls][metric] for cls in classes]
        offset = (i - 1) * width
        bars   = ax.bar(x + offset, vals, width,
                        label=metric,
                        color=["#2ecc71", "#3498db", "#95a5a6"][i],
                        edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.002,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Classification Report per Cluster (Precision, Recall, F1-Score)",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Cluster {i}\n({c})" for i, c in enumerate(classes)])
    ax.set_ylim(0.85, 1.02)
    ax.axhline(0.96, color="red", linestyle="--", linewidth=0.8, alpha=0.6,
               label="Paper target (0.96)")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Figure 5 saved: {save_path}")


def plot_batch_performance(
    batch_accuracies: list,
    batch_f1_scores:  list,
    save_path: str,
) -> None:
    """
    Figure 6: Model Accuracy and F1-Score Over Sequential Batches.
    Should remain above 0.95 with one dip around batch 14 (paper Section 6.3).
    """
    n        = len(batch_accuracies)
    batches  = list(range(1, n + 1))

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(batches, batch_accuracies, "o-", color="#e74c3c",
            linewidth=2, markersize=5, label="Accuracy")
    ax.plot(batches, batch_f1_scores,  "s--", color="#f39c12",
            linewidth=2, markersize=5, label="Macro F1-Score")
    ax.axhline(0.95, color="gray", linestyle=":", linewidth=1, alpha=0.8,
               label="Threshold (0.95)")

    ax.set_xlabel("Batch Number", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Over Sequential Batches", fontsize=13, fontweight="bold")
    ax.set_xticks(batches)
    ax.set_ylim(0.80, 1.01)
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Figure 6 saved: {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list,
    save_path: str,
) -> None:
    """
    Figure 7: Combined Confusion Matrix (paper Section 6.4).
    High agreement expected, especially for 'Medium' class.
    Misclassifications mainly between adjacent levels (High↔Medium).
    """
    cm  = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=classes, yticklabels=classes,
        cmap="Blues",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Combined Confusion Matrix Across All Batches", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Figure 7 saved: {save_path}")


def run_full_evaluation() -> None:
    """
    Run all evaluations and generate all paper plots.
    """
    logger.info("Loading model...")
    rf, encoder = load_model()
    classes     = encoder.classes_.tolist()

    logger.info("Loading test data...")
    df         = load_training_data(LABELED_DATA_PATH, n_rows=TRAINING_SAMPLE)
    df         = df.dropna(subset=["congestion_label"])
    X, y, _    = prepare_features(df, encoder)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    y_pred     = rf.predict(X_test)

    # ── Figure 4: Feature Importances ────────────────────────────────────────
    plot_feature_importances(
        rf,
        save_path=os.path.join(PLOTS_DIR, "fig4_feature_importances.png")
    )

    # ── Figure 5: Classification Report per Cluster ──────────────────────────
    plot_classification_report_per_cluster(
        y_test, y_pred, classes,
        save_path=os.path.join(PLOTS_DIR, "fig5_classification_report.png")
    )

    # ── Figure 6: Batch Performance ───────────────────────────────────────────
    # Load batch metrics from saved report
    report_path = "ml/saved_models/evaluation_report.json"
    if os.path.exists(report_path):
        with open(report_path) as f:
            report = json.load(f)
        batch_acc = report["batch_stability"]["batch_accuracies"]
        batch_f1  = report["batch_stability"]["batch_f1_scores"]
    else:
        logger.warning("No evaluation report found. Generating batch metrics now...")
        from ml.random_forest_model import evaluate_over_batches
        bm        = evaluate_over_batches(rf, encoder, LABELED_DATA_PATH, n_batches=20)
        batch_acc = bm["batch_accuracies"]
        batch_f1  = bm["batch_f1_scores"]

    plot_batch_performance(
        batch_acc, batch_f1,
        save_path=os.path.join(PLOTS_DIR, "fig6_batch_performance.png")
    )

    # ── Figure 7: Confusion Matrix ────────────────────────────────────────────
    plot_confusion_matrix(
        y_test, y_pred, classes,
        save_path=os.path.join(PLOTS_DIR, "fig7_confusion_matrix.png")
    )

    logger.info("=" * 60)
    logger.info("ALL EVALUATION PLOTS GENERATED")
    logger.info(f"  Location: {os.path.abspath(PLOTS_DIR)}")
    logger.info("=" * 60)


if __name__ == "__main__":
    run_full_evaluation()
