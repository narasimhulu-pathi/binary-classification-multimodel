import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    matthews_corrcoef, confusion_matrix, classification_report
)

from config.settings import TARGET_LABELS

CLASS_NAMES = list(TARGET_LABELS)


def evaluate_model(name, pipeline, X, y):
    """Score a fitted pipeline on labelled data."""
    y_pred = pipeline.predict(X)
    y_proba = pipeline.predict_proba(X)[:, 1]

    # ROC-AUC is undefined when the labels contain only one class
    has_both_classes = len(np.unique(y)) == 2

    return {
        "Model Name": name,
        "Accuracy": accuracy_score(y, y_pred),
        "AUC": roc_auc_score(y, y_proba) if has_both_classes else np.nan,
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1": f1_score(y, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y, y_pred),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=[0, 1]),
        "classification_report": classification_report(
            y, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0
        ),
        "has_both_classes": has_both_classes,
        "y_test": y,
        "y_pred": y_pred,
        "y_proba": y_proba
    }


def print_metrics(name, y_true, y_pred, y_prob):
    print(f"--- {name} ---")
    print("Accuracy :", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall   :", recall_score(y_true, y_pred))
    print("F1 Score :", f1_score(y_true, y_pred))
    print("AUC      :", roc_auc_score(y_true, y_prob))
    print("MCC      :", matthews_corrcoef(y_true, y_pred))
    print()
