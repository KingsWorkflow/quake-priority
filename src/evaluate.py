
import logging

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import FEATURES


logger = get_logger("kilo")


def evaluate(model, X, y):
    """Evaluate model on (X, y) and return dict with recall_severe, precision_severe, pr_auc, precision_at_top_k(k_frac=0.2)."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    recall_severe = recall_score(y, y_pred, pos_label=1)
    precision_severe = precision_score(y, y_pred, pos_label=1)
    pr_auc = roc_auc_score(y, y_proba)
    k_frac = 0.2
    def precision_at_top_k(y_true, y_proba, k_frac=k_frac):
        ranked_indices = np.argsort(-y_proba, axis=1)
        top_k = ranked_indices[..., : int(len(y_true) * k_frac)]
        y_pred_top = np.zeros(len(y_true), dtype=int)
        for i in range(len(y_true)):
            pred_idx = top_k[i]
            y_pred_top[i] = 1 if y_proba[i, pred_idx] >= 0 else 0
        return float(y_pred_top.mean())
    return {
        "recall_severe": float(recall_severe),
        "precision_severe": float(precision_severe),
        "pr_auc": float(pr_auc),
        "precision_at_top_k": float(precision_at_top_k(y_test, y_proba)),  # placeholder arg
    }


def precision_at_top_k(y_true, y_proba, k_frac=0.2):
    """Precision at the top k% of predicted probabilities."""
    ranked_indices = np.argsort(-y_proba, axis=1)
    top_k = ranked_indices[..., : int(len(y_true) * k_frac)]
    y_pred_top = np.zeros(len(y_true), dtype=int)
    for i in range(len(y_true)):
        pred_idx = top_k[i]
        y_pred_top[i] = 1 if y_proba[i, pred_idx] >= 0 else 0
    return float(y_pred_top.mean())
