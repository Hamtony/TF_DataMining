"""Métricas y selección de umbral."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from . import config as C


def binary_metrics(y_true, proba, thr=0.5) -> dict:
    y_true = np.asarray(y_true); pred = (np.asarray(proba) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(thr),
        "f1_macro": f1_score(y_true, pred, average="macro"),
        "recall_dropout": recall_score(y_true, pred, zero_division=0),
        "precision_dropout": precision_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
        "cost": C.COST_FN * fn + C.COST_FP * fp,
    }


def choose_threshold(y_true, proba, c_fn=C.COST_FN, c_fp=C.COST_FP):
    """Umbral que minimiza el costo esperado. Se llama SOLO con predicciones OOF de train."""
    grid = np.linspace(0.05, 0.95, 91)
    y_true = np.asarray(y_true)
    costs = []
    for t in grid:
        pred = proba >= t
        costs.append(c_fn * np.sum((~pred) & (y_true == 1)) + c_fp * np.sum(pred & (y_true == 0)))
    i = int(np.argmin(costs))
    return float(grid[i]), grid, np.array(costs)
