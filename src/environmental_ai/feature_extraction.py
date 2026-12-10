"""EcoHolo-6G Phase 1, Week 3 — environmental feature extraction.

Per-tile / per-region features from processed DALES 2 points (report
§6.2). Two levels:

* per-point features are already in the processed .npz files
  (intensity, height above ground, local density, local Z std-dev);
* per-cell features aggregate those over a regular grid (default
  10 m, ``configs/preprocessing_config.yaml`` importance_map grid)
  for the change detector and the importance map.

Only features actually available in DALES 2 are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cell_features(points: np.ndarray, labels: np.ndarray,
                  vegetation: np.ndarray, features: np.ndarray,
                  grid_resolution_m: float = 10.0) -> pd.DataFrame:
    """Aggregate per-point data into one row per occupied grid cell.

    Columns: cell_x, cell_y (grid indices), x_min/y_min (cell origin,
    metres, tile-local), n_points, veg_fraction, tree_fraction,
    mean_height_above_ground, mean_intensity, mean_density,
    mean_z_std, veg_points, tree_points. Feature columns of
    ``features`` are [intensity01, height_above_ground, density, z_std].
    """
    x_min, y_min = float(points[:, 0].min()), float(points[:, 1].min())
    ix = ((points[:, 0] - x_min) / grid_resolution_m).astype(int)
    iy = ((points[:, 1] - y_min) / grid_resolution_m).astype(int)
    keys = np.stack([ix, iy], axis=1)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    n_cells = len(uniq)
    n_points = np.bincount(inverse, minlength=n_cells).astype(int)
    veg = vegetation.astype(float)
    tree = (labels == 5).astype(float)
    veg_points = np.bincount(inverse, weights=veg, minlength=n_cells)
    tree_points = np.bincount(inverse, weights=tree, minlength=n_cells)
    hag = features[:, 1]
    inten = features[:, 0]
    dens = features[:, 2]
    zstd = features[:, 3]
    rows = {
        "cell_x": uniq[:, 0], "cell_y": uniq[:, 1],
        "x_min": x_min + uniq[:, 0] * grid_resolution_m,
        "y_min": y_min + uniq[:, 1] * grid_resolution_m,
        "n_points": n_points,
        "veg_points": veg_points.astype(int),
        "tree_points": tree_points.astype(int),
        "veg_fraction": veg_points / np.maximum(n_points, 1),
        "tree_fraction": tree_points / np.maximum(n_points, 1),
        "mean_height_above_ground": np.bincount(inverse, weights=hag, minlength=n_cells) / np.maximum(n_points, 1),
        "mean_intensity": np.bincount(inverse, weights=inten, minlength=n_cells) / np.maximum(n_points, 1),
        "mean_density": np.bincount(inverse, weights=dens, minlength=n_cells) / np.maximum(n_points, 1),
        "mean_z_std": np.bincount(inverse, weights=zstd, minlength=n_cells) / np.maximum(n_points, 1),
    }
    return pd.DataFrame(rows)


def tile_summary(points: np.ndarray, labels: np.ndarray,
                 vegetation: np.ndarray, features: np.ndarray,
                 tile: str) -> dict:
    """One-row summary of a processed tile's environmental features."""
    from src.data.dataset_loader import class_histogram
    hist = class_histogram(labels)
    return {
        "tile": tile,
        "n_points": int(len(points)),
        "veg_fraction": float(vegetation.mean()) if len(vegetation) else 0.0,
        "tree_fraction": float((labels == 5).mean()) if len(labels) else 0.0,
        "ground_fraction": float((labels == 0).mean()) if len(labels) else 0.0,
        "mean_height_above_ground": float(features[:, 1].mean()),
        "mean_intensity": float(features[:, 0].mean()),
        "mean_density": float(features[:, 2].mean()),
        "z_range_m": float(points[:, 2].max() - points[:, 2].min()),
        "class_histogram": hist,
    }
