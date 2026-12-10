"""EcoHolo-6G Phase 1, Week 3 — point-cloud utilities (NumPy/SciPy).

Open3D could not be installed on this VM (pip downloads from PyPI fail
with a network/connectivity error, verified twice on 10 Dec 2026), so
all geometry here is implemented with NumPy + SciPy. The functions are
the fallback named in ``requirements.txt``; the API mirrors what the
Open3D path would have provided so Open3D can be swapped in later
without changing callers.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Voxel-grid downsample; returns indices of one kept point per voxel.

    Keeps the first point (in input order) falling in each occupied
    voxel. ``points`` is (N, 3).
    """
    if len(points) == 0:
        return np.empty(0, dtype=np.int64)
    keys = np.floor(points / voxel_size).astype(np.int64)
    # Structured view so np.unique works on rows.
    view = np.ascontiguousarray(keys).view(
        np.dtype((np.void, keys.dtype.itemsize * keys.shape[1])))
    _, first_idx = np.unique(view, return_index=True)
    return np.sort(first_idx)


def statistical_outlier_removal(points: np.ndarray, nb_neighbors: int = 20,
                                std_ratio: float = 2.0,
                                seed: int = 42) -> np.ndarray:
    """Boolean inlier mask (SOR, as in Open3D's remove_statistical_outlier).

    For each point, the mean distance to its ``nb_neighbors`` nearest
    neighbours is computed; points whose mean distance exceeds
    ``mean + std_ratio * std`` over all points are outliers.
    On very large clouds a deterministic subsample (seed 42) is used to
    estimate the global mean/std, but the per-point distances are
    computed for every point.
    """
    n = len(points)
    if n == 0:
        return np.empty(0, dtype=bool)
    k = min(nb_neighbors, n - 1)
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=k + 1, workers=-1)
    mean_dist = dists[:, 1:].mean(axis=1)
    if n > 200_000:
        rng = np.random.default_rng(seed)
        sample = rng.choice(n, size=200_000, replace=False)
        mu, sd = float(mean_dist[sample].mean()), float(mean_dist[sample].std())
    else:
        mu, sd = float(mean_dist.mean()), float(mean_dist.std())
    return mean_dist <= mu + std_ratio * sd


def ground_height_grid(points: np.ndarray, labels: np.ndarray,
                       ground_class: int = 0, cell_size: float = 10.0,
                       tile_extent: tuple[float, float, float, float] | None = None
                       ) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Per-cell median ground height on a regular grid.

    Returns ``(grid, origin)`` where ``grid`` is (ny, nx) of median Z of
    ground-class points per cell (NaN where a cell has no ground point)
    and ``origin`` is (x_min, y_min, cell_size). NaN cells are filled
    with the global median ground height.
    """
    if tile_extent is None:
        x_min, y_min = float(points[:, 0].min()), float(points[:, 1].min())
        x_max, y_max = float(points[:, 0].max()), float(points[:, 1].max())
    else:
        x_min, y_min, x_max, y_max = tile_extent
    nx = max(1, int(np.ceil((x_max - x_min) / cell_size)))
    ny = max(1, int(np.ceil((y_max - y_min) / cell_size)))
    ground = labels == ground_class
    gx = np.clip(((points[ground, 0] - x_min) / cell_size).astype(int), 0, nx - 1)
    gy = np.clip(((points[ground, 1] - y_min) / cell_size).astype(int), 0, ny - 1)
    gz = points[ground, 2]
    grid = np.full((ny, nx), np.nan)
    # Median per cell via sorting by cell index.
    flat = gy * nx + gx
    order = np.argsort(flat, kind="stable")
    flat_s, gz_s = flat[order], gz[order]
    bounds = np.searchsorted(flat_s, np.arange(nx * ny + 1))
    for cell in range(nx * ny):
        s, e = bounds[cell], bounds[cell + 1]
        if e > s:
            grid[cell // nx, cell % nx] = float(np.median(gz_s[s:e]))
    fill = float(np.nanmedian(grid)) if np.isfinite(grid).any() else 0.0
    grid = np.where(np.isfinite(grid), grid, fill)
    return grid, (x_min, y_min, cell_size)


def height_above_ground(points: np.ndarray, labels: np.ndarray,
                        ground_class: int = 0, cell_size: float = 10.0
                        ) -> np.ndarray:
    """Height above the local ground surface (metres) per point."""
    grid, (x_min, y_min, cs) = ground_height_grid(points, labels, ground_class,
                                                  cell_size)
    ix = np.clip(((points[:, 0] - x_min) / cs).astype(int), 0, grid.shape[1] - 1)
    iy = np.clip(((points[:, 1] - y_min) / cs).astype(int), 0, grid.shape[0] - 1)
    return (points[:, 2] - grid[iy, ix]).astype(np.float64)


def local_density(points: np.ndarray, radius: float = 1.0) -> np.ndarray:
    """Number of neighbours within ``radius`` metres (excluding self)."""
    tree = cKDTree(points)
    counts = tree.query_ball_point(points, r=radius, workers=-1, return_length=True)
    return np.maximum(np.asarray(counts, dtype=np.float64) - 1.0, 0.0)


def local_z_std(points: np.ndarray, k: int = 16) -> np.ndarray:
    """Std-dev of neighbour Z within the k nearest neighbours."""
    n = len(points)
    kk = min(k, n - 1)
    tree = cKDTree(points)
    _, idx = tree.query(points, k=kk + 1, workers=-1)
    return points[idx[:, 1:], 2].std(axis=1)


def normalize_block(points: np.ndarray) -> np.ndarray:
    """Centre a point block on its centroid and scale to unit max radius."""
    c = points.mean(axis=0)
    centred = points - c
    scale = np.linalg.norm(centred, axis=1).max()
    if scale > 0:
        centred = centred / scale
    return centred.astype(np.float32)
