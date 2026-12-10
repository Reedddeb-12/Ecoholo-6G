"""EcoHolo-6G Phase 1, Week 3 — evaluation metrics (report §13).

Binary (and per-class) precision / recall / F1 / IoU / accuracy with
macro averaging. Pure NumPy + scikit-learn; no fabricated values —
every number comes from an actual run.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix as sk_confusion_matrix


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                   positive_label: int = 1) -> dict[str, float]:
    """Precision/recall/F1/IoU/accuracy for one binary class."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == positive_label) & (y_pred == positive_label)).sum())
    fp = int(((y_true != positive_label) & (y_pred == positive_label)).sum())
    fn = int(((y_true == positive_label) & (y_pred != positive_label)).sum())
    tn = int(((y_true != positive_label) & (y_pred != positive_label)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    return {"precision": precision, "recall": recall, "f1": f1,
            "iou": iou, "accuracy": acc, "tp": tp, "fp": fp, "fn": fn,
            "tn": tn, "n": int(len(y_true))}


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                      labels: list[int], label_names: list[str]
                      ) -> dict[str, dict[str, float]]:
    """Per-class binary metrics plus a macro average over classes."""
    out: dict[str, dict[str, float]] = {}
    for lab, name in zip(labels, label_names):
        out[name] = binary_metrics(y_true, y_pred, positive_label=lab)
    macro = {k: float(np.mean([out[n][k] for n in label_names]))
             for k in ("precision", "recall", "f1", "iou", "accuracy")}
    macro["n"] = int(len(y_true))
    out["macro"] = macro
    return out


def confusion_matrix_array(y_true: np.ndarray, y_pred: np.ndarray,
                           labels: list[int]) -> np.ndarray:
    """Confusion matrix rows = true, columns = predicted."""
    return sk_confusion_matrix(y_true, y_pred, labels=labels)
