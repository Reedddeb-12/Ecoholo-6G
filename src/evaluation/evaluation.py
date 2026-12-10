"""EcoHolo-6G Phase 1, Week 3 — evaluation orchestration.

Evaluates a trained vegetation classifier on whole processed tiles
(per-point predictions), computes per-class + macro metrics (report
§13) and the confusion matrix, and appends one row per experiment to
``experiments/results/experiment_metrics.csv``. Classification and
change detection are separate experiments with separate rows/tables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.environmental_ai.vegetation_classifier import PointNetSeg, predict_points
from src.evaluation.metrics import confusion_matrix_array, per_class_metrics

CLASS_LABELS = [0, 1]
CLASS_NAMES = ["non-vegetation", "vegetation"]

# Fixed column order for experiments/results/experiment_metrics.csv.
# Every row (classification or change detection) is written with these
# columns so appended rows can never drift out of alignment.
METRICS_COLUMNS = [
    "experiment", "task", "split", "n_points",
    "precision_macro", "recall_macro", "f1_macro", "iou_macro", "accuracy",
    "precision_vegetation", "recall_vegetation", "f1_vegetation",
    "iou_vegetation",
    "precision_non_vegetation", "recall_non_vegetation", "f1_non_vegetation",
    "iou_non_vegetation",
    "false_positive_rate_unchanged", "n_cells_evaluated", "n_changed_true",
    "n_flagged", "n_excluded", "checkpoint", "seconds",
]


def load_model(checkpoint_path: str | Path, dropout: float = 0.3) -> PointNetSeg:
    """Load a PointNet checkpoint (CPU)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = PointNetSeg(dropout=dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def evaluate_tiles(model: PointNetSeg, tiles: list[dict],
                   num_points: int = 1024, seed: int = 42,
                   log_fn=print) -> dict:
    """Per-point evaluation over whole tiles; returns metrics + arrays."""
    y_true_all, y_pred_all, prob_all = [], [], []
    per_tile = {}
    for tile in tiles:
        pred, prob = predict_points(model, tile["points"], tile["features"],
                                    num_points=num_points, seed=seed)
        y_true = tile["vegetation"].astype(int)
        y_true_all.append(y_true)
        y_pred_all.append(pred)
        prob_all.append(prob)
        m = per_class_metrics(y_true, pred, CLASS_LABELS, CLASS_NAMES)
        per_tile[tile["tile"]] = m
        log_fn(f"tile {tile['tile']}: n={len(y_true)} "
               f"veg_acc={m['vegetation']['accuracy']:.4f} "
               f"veg_f1={m['vegetation']['f1']:.4f} "
               f"macro_f1={m['macro']['f1']:.4f}")
    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)
    prob = np.concatenate(prob_all)
    metrics = per_class_metrics(y_true, y_pred, CLASS_LABELS, CLASS_NAMES)
    cm = confusion_matrix_array(y_true, y_pred, CLASS_LABELS)
    return {"metrics": metrics, "confusion_matrix": cm,
            "y_true": y_true, "y_pred": y_pred, "prob": prob,
            "per_tile": per_tile}


def append_metrics_row(csv_path: str | Path, row: dict) -> None:
    """Append one experiment row to the metrics CSV (create if needed).

    Rows are always written in METRICS_COLUMNS order; missing columns
    are left blank. (A previous version appended each row's own column
    set, which misaligned the change-detection rows — fixed 10 Dec 2026
    by rebuilding the CSV from the per-experiment JSON files.)
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: row.get(k, "") for k in METRICS_COLUMNS}])
    if csv_path.exists():
        df.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        df.to_csv(csv_path, index=False)
