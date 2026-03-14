"""
evaluate.py
-----------
Evaluation metrics for inferred GRN vs ground-truth GRN.

Metrics:
    AUROC   — Area Under ROC Curve
    AUPRC   — Area Under Precision-Recall Curve
    F1      — F1 score at a fixed threshold
    Precision / Recall at threshold
    Edge accuracy
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)


def flatten_off_diagonal(matrix: np.ndarray):
    """Flatten a square matrix, excluding diagonal elements."""
    N = matrix.shape[0]
    mask = ~np.eye(N, dtype=bool)
    return matrix[mask]


def evaluate_network(
    W_learned: np.ndarray,
    adj_true: np.ndarray,
    threshold: float = 0.1,
) -> dict:
    """
    Evaluate inferred GRN against ground truth.

    Parameters
    ----------
    W_learned : (N, N) float array  — raw learned interaction weights
    adj_true  : (N, N) int   array  — ground-truth binary adjacency
    threshold : float               — |W| > threshold → predicted edge

    Returns
    -------
    metrics : dict
    """
    # Work on off-diagonal elements only
    scores = np.abs(flatten_off_diagonal(W_learned))
    labels = flatten_off_diagonal(adj_true)

    # Binarise predictions
    preds = (scores > threshold).astype(int)

    # Guard: both classes must be present for ROC/PR
    if labels.sum() == 0 or labels.sum() == len(labels):
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = roc_auc_score(labels, scores)
        auprc = average_precision_score(labels, scores)

    f1    = f1_score(labels, preds, zero_division=0)
    prec  = precision_score(labels, preds, zero_division=0)
    rec   = recall_score(labels, preds, zero_division=0)
    acc   = (preds == labels).mean()

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()

    metrics = {
        "AUROC":     auroc,
        "AUPRC":     auprc,
        "F1":        f1,
        "Precision": prec,
        "Recall":    rec,
        "Accuracy":  acc,
        "TP": int(tp), "FP": int(fp),
        "TN": int(tn), "FN": int(fn),
    }
    return metrics


def print_metrics(metrics: dict):
    """Pretty-print the evaluation metrics table."""
    print("\n" + "=" * 45)
    print("        GRN Inference Evaluation Metrics")
    print("=" * 45)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<12}: {v:.4f}")
        else:
            print(f"  {k:<12}: {v}")
    print("=" * 45 + "\n")
