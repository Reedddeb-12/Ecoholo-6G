"""EcoHolo-6G Phase 1, Weeks 3-4 — synthetic change detection.

SYNTHETIC CHANGE ONLY. There is no temporally paired 3D environmental
dataset (research gap 4; Week 2 decision (a)), so change is generated
by controlled vegetation removal on DALES 2 tiles (seed 42) with an
exact ground-truth change mask. Nothing here is real deforestation
and no output may be presented as such.

Rules (binding, from ``research/dataset_selection.md`` §4):
1. Synthetic files live under ``data/synthetic/``, are named
   ``synthetic_*``, and carry the change parameters in metadata.
2. Classification and change detection are separate experiments.
3. Real temporal change is claimed only with real temporal data.
4. Missing or misaligned points are NEVER classified as
   deforestation: change is applied only inside declared patches;
   everything outside a patch is unchanged by construction, so a
   detection outside a patch is a false positive by definition, and
   regions whose alignment error exceeds ``max_alignment_error_m``
   are excluded, not flagged.

ChangeScore(r) (from ``configs/preprocessing_config.yaml``): the
difference of an environmental feature in region r across the two
observations, normalised by the combined measurement uncertainty:

    ChangeScore(r) = |f_after(r) - f_before(r)| / sqrt(u_before^2 + u_after^2)

where f is the vegetation fraction in the region and u is its
binomial standard error sqrt(p(1-p)/n). A region is flagged as
changed only if ChangeScore > 3 AND |Δveg_fraction| > 0.10.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.environmental_ai.feature_extraction import cell_features

SEED = 42


def make_synthetic_pair(processed: dict, patches: list[dict],
                        removal_fraction: float = 0.6,
                        seed: int = SEED) -> dict:
    """Apply controlled vegetation removal inside declared patches.

    ``patches``: list of dicts with x_min, x_max, y_min, y_max (tile-local
    metres). Vegetation points inside a patch are removed with
    probability ``removal_fraction`` (seed 42). Returns a dict with the
    altered point arrays, a boolean ``removed`` mask aligned with the
    input points, and the parameters (for metadata).
    """
    rng = np.random.default_rng(seed)
    points = processed["points"]
    veg = processed["vegetation"]
    inside = np.zeros(len(points), dtype=bool)
    for p in patches:
        inside |= ((points[:, 0] >= p["x_min"]) & (points[:, 0] < p["x_max"])
                   & (points[:, 1] >= p["y_min"]) & (points[:, 1] < p["y_max"]))
    candidate = inside & veg
    removed = np.zeros(len(points), dtype=bool)
    removed[candidate] = rng.random(int(candidate.sum())) < removal_fraction
    keep = ~removed
    altered = {
        "points": points[keep], "labels": processed["labels"][keep],
        "vegetation": veg[keep], "features": processed["features"][keep],
        "tile": processed["tile"],
    }
    return {"altered": altered, "removed": removed, "inside_patch": inside,
            "patches": patches, "removal_fraction": removal_fraction,
            "seed": seed, "n_removed": int(removed.sum()),
            "n_veg_in_patches": int(candidate.sum())}


def ground_truth_cell_mask(baseline_cells: pd.DataFrame, patches: list[dict],
                           min_baseline_veg_fraction: float = 0.05
                           ) -> np.ndarray:
    """Exact change mask at cell level: a cell is truly changed if it
    overlaps a removal patch AND had vegetation before the change."""
    changed = np.zeros(len(baseline_cells), dtype=bool)
    for p in patches:
        overlap = ((baseline_cells["x_min"] < p["x_max"])
                   & (baseline_cells["x_min"] + 10.0 > p["x_min"])
                   & (baseline_cells["y_min"] < p["y_max"])
                   & (baseline_cells["y_min"] + 10.0 > p["y_min"]))
        changed |= overlap.to_numpy()
    changed &= (baseline_cells["veg_fraction"].to_numpy()
                >= min_baseline_veg_fraction)
    return changed


def detect_change(baseline_cells: pd.DataFrame, altered_cells: pd.DataFrame,
                  grid_resolution_m: float = 10.0,
                  min_points_per_region: int = 50,
                  max_alignment_error_m: float = 1.0,
                  score_threshold: float = 3.0,
                  min_veg_fraction_drop: float = 0.10,
                  alignment_error_m: float = 0.0) -> pd.DataFrame:
    """Compare corresponding regions and flag significant change.

    Cells are matched on (cell_x, cell_y). ``alignment_error_m`` is the
    spatial registration error between the two observations; for the
    synthetic pair it is 0.0 by construction (identical coordinates).
    Cells with fewer than ``min_points_per_region`` points in either
    observation, or with alignment error above the threshold, are
    marked excluded (never flagged). Returns the merged cell table
    with change_score, delta_veg_fraction, flagged and excluded columns.
    """
    merged = baseline_cells.merge(
        altered_cells, on=["cell_x", "cell_y"], how="outer",
        suffixes=("_before", "_after"))
    for col in ("n_points_before", "n_points_after", "veg_fraction_before",
                "veg_fraction_after", "mean_height_above_ground_before",
                "mean_height_above_ground_after"):
        merged[col] = merged[col].fillna(0.0)
    p_b = merged["veg_fraction_before"].to_numpy()
    p_a = merged["veg_fraction_after"].to_numpy()
    n_b = merged["n_points_before"].to_numpy()
    n_a = merged["n_points_after"].to_numpy()
    u_b = np.sqrt(np.clip(p_b * (1 - p_b), 0, None) / np.maximum(n_b, 1))
    u_a = np.sqrt(np.clip(p_a * (1 - p_a), 0, None) / np.maximum(n_a, 1))
    denom = np.sqrt(u_b ** 2 + u_a ** 2)
    delta = p_a - p_b
    merged["delta_veg_fraction"] = delta
    merged["uncertainty_combined"] = denom
    merged["change_score"] = np.where(denom > 0, np.abs(delta) / np.maximum(denom, 1e-9), 0.0)
    merged["delta_mean_height"] = (merged["mean_height_above_ground_after"]
                                   - merged["mean_height_above_ground_before"])
    merged["excluded"] = ((np.minimum(n_b, n_a) < min_points_per_region)
                          | (alignment_error_m > max_alignment_error_m))
    merged["flagged_change"] = ((~merged["excluded"])
                                & (merged["change_score"] > score_threshold)
                                & (merged["delta_veg_fraction"] < -min_veg_fraction_drop))
    merged["is_synthetic"] = True
    return merged


def evaluate_change_detection(detected: np.ndarray, ground_truth: np.ndarray,
                              excluded: np.ndarray | None = None
                              ) -> dict:
    """Cell-level detection metrics against the exact synthetic mask.

    Excluded cells are removed from the evaluation (they were never
    flagged). Also reports false positives on unchanged areas:
    FP / (number of truly unchanged, non-excluded cells).
    """
    from src.evaluation.metrics import binary_metrics
    det = np.asarray(detected, dtype=bool)
    gt = np.asarray(ground_truth, dtype=bool)
    if excluded is not None:
        keep = ~np.asarray(excluded, dtype=bool)
        det, gt = det[keep], gt[keep]
    m = binary_metrics(gt.astype(int), det.astype(int), positive_label=1)
    n_unchanged = int((~gt).sum())
    fp_unchanged = int(((~gt) & det).sum())
    m["false_positive_rate_unchanged"] = (
        fp_unchanged / n_unchanged if n_unchanged else 0.0)
    m["n_cells_evaluated"] = int(len(gt))
    m["n_changed_true"] = int(gt.sum())
    m["n_flagged"] = int(det.sum())
    m["n_excluded"] = int(excluded.sum()) if excluded is not None else 0
    return m


def save_synthetic_pair(result: dict, out_dir: str | Path,
                        baseline_cells: pd.DataFrame) -> dict[str, Path]:
    """Save the altered cloud + ground-truth mask under data/synthetic/."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tile = result["altered"]["tile"]
    alt_path = out_dir / f"synthetic_{tile}_altered.npz"
    np.savez_compressed(
        alt_path, points=result["altered"]["points"],
        labels=result["altered"]["labels"],
        vegetation=result["altered"]["vegetation"],
        features=result["altered"]["features"], tile=np.array(tile))
    mask_path = out_dir / f"synthetic_{tile}_change_mask.npz"
    np.savez_compressed(
        mask_path, removed=result["removed"],
        inside_patch=result["inside_patch"],
        patches=np.array([f"{p['x_min']},{p['x_max']},{p['y_min']},{p['y_max']}"
                          for p in result["patches"]]),
        removal_fraction=np.array(result["removal_fraction"]),
        seed=np.array(result["seed"]),
        n_removed=np.array(result["n_removed"]))
    return {"altered": alt_path, "mask": mask_path}
