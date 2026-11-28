
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
)
from src.utils import get_logger
logger = get_logger("kilo")


def evaluate(model, X, y):
    """Evaluate model on (X, y) and return dict with recall_severe, precision_severe, pr_auc, precision_at_top_k(k_frac=0.2)."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    recall_severe = recall_score(y, y_pred, pos_label=1)
    precision_severe = precision_score(y, y_pred, pos_label=1)
    pr_auc = average_precision_score(y, y_proba)
    top_k_precision = precision_at_top_k(y, y_proba)
    zero_division = 0
    return {
        "recall_severe": float(recall_score(y, y_pred, pos_label=1, zero_division=zero_division)),
        "precision_severe": float(precision_score(y, y_pred, pos_label=1, zero_division=zero_division)),
        "pr_auc": float(pr_auc),
        "precision_at_top_k": float(top_k_precision),
    }


def precision_at_top_k(y_true, y_proba, k_frac=0.2):
    """Precision at the top k% of predicted probabilities."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    k = max(1, int(len(y_true) * k_frac))
    top_k = np.argsort(-y_proba)[:k]
    return float(y_true[top_k].mean())
