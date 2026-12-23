import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_auc_score,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.dataset import get_datasets

MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


def evaluate_model():
    print("1. Loading test dataset...")
    _, _, test_ds = get_datasets()

    model_path = os.path.join(MODELS_DIR, "visionguard_final.keras")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "best_model.keras")

    print(f"2. Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)

    print("3. Running predictions on test set...")
    y_true = np.concatenate([y for _, y in test_ds], axis=0).flatten().astype(int)
    y_prob = model.predict(test_ds, verbose=0).flatten()
    y_pred = (y_prob > 0.5).astype(int)

    # Class mapping: 0 = DEFECTIVE (def_front), 1 = NORMAL (ok_front)
    class_names = ["DEFECTIVE (0)", "NORMAL (1)"]

    acc = accuracy_score(y_true, y_pred)
    defect_recall = recall_score(y_true, y_pred, pos_label=0)
    defect_precision = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    defect_f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    roc_auc = roc_auc_score(1 - y_true, 1 - y_prob)  # AUC for Defective class (0)

    report_str = classification_report(y_true, y_pred, target_names=class_names, digits=4)

    header = (
        "==================================================\n"
        " VisionGuard — Test Set Evaluation Report\n"
        "==================================================\n"
        f"Accuracy:                {acc:.4f}  (Target > 0.90)\n"
        f"Defect Recall:           {defect_recall:.4f}  (Target > 0.85)\n"
        f"Defect Precision:        {defect_precision:.4f}\n"
        f"Defect F1-Score:         {defect_f1:.4f}\n"
        f"ROC-AUC (Defect vs OK):  {roc_auc:.4f}  (Target > 0.92)\n"
        "--------------------------------------------------\n"
        "Per-Class Classification Report:\n"
        + report_str
    )
    print("\n" + header)

    report_path = os.path.join(REPORTS_DIR, "evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(header)
    print(f"✅ Saved text report: {report_path}")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Defective", "Normal"],
        yticklabels=["Defective", "Normal"],
    )
    plt.title("VisionGuard — Confusion Matrix (Test Set)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved confusion matrix: {cm_path}")

    # ROC Curve (Defect = positive class 0)
    y_true_defect = (y_true == 0).astype(int)
    y_score_defect = 1.0 - y_prob
    fpr, tpr, _ = roc_curve(y_true_defect, y_score_defect)
    roc_auc_val = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC Curve (AUC = {roc_auc_val:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Defect Detection)")
    plt.title("VisionGuard — ROC Curve (Defective Class)")
    plt.legend(loc="lower right")
    roc_path = os.path.join(REPORTS_DIR, "roc_curve.png")
    plt.savefig(roc_path, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved ROC curve: {roc_path}")


if __name__ == "__main__":
    evaluate_model()