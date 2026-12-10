"""EcoHolo-6G Phase 1, Week 3 — preprocessing.

Pipeline (report §6.2): load via the Week 2 loader path, random
subsample (seed 42, documented per run — the full 77M-point tiles do
not fit this VM's ~8 GB RAM alongside a training run), statistical
outlier removal, voxel downsampling, ground-height estimation,
feature extraction, spatial partitioning into 50 m tiles.

Only features actually present in DALES 2 are used: x, y, z,
intensity, height above ground, local point density, local Z std-dev
(a geometric feature computable from XYZ alone).

Memory note: tiles are 11-18M points. The loader reads a tile in
1M-point laspy chunks and keeps only a random fraction, so peak RAM
stays ~1 GB. ``load_tile_subsample`` is the only place a full tile is
touched, and it never materialises the whole tile as float64 arrays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import laspy
except ImportError:  # pragma: no cover
    laspy = None  # type: ignore[assignment]

from src.data.pointcloud_utils import (
    ground_height_grid,
    height_above_ground,
    local_density,
    local_z_std,
    statistical_outlier_removal,
    voxel_downsample,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "dales2"
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

SEED = 42


def load_tile_subsample(path: str | Path, target_points: int,
                        seed: int = SEED, chunk_size: int = 1_000_000
                        ) -> dict[str, np.ndarray]:
    """Load a tile as a uniform random subsample of ``target_points``.

    Reads in laspy chunks and keeps each point with probability
    ``target_points / header_point_count`` (seed 42). Returns points
    (N, 3) float64 in the file's local coordinates, labels (N,) int64,
    intensity (N,) float64, tile stem. The realised N is close to, not
    exactly, ``target_points``; the exact N is recorded by the caller.
    """
    if laspy is None:
        raise ImportError("laspy is required: pip install laspy lazrs")
    path = Path(path)
    with laspy.open(path) as fh:
        total = int(fh.header.point_count)
        frac = min(1.0, target_points / max(total, 1))
        rng = np.random.default_rng(seed)
        pts, labs, inten = [], [], []
        for chunk in fh.chunk_iterator(chunk_size):
            n = len(chunk.x)
            keep = rng.random(n) < frac
            if not keep.any():
                continue
            pts.append(np.vstack([chunk.x[keep], chunk.y[keep],
                                  chunk.z[keep]]).T.astype(np.float64))
            labs.append(np.asarray(chunk.classification[keep], dtype=np.int64))
            try:
                inten.append(np.asarray(chunk.intensity[keep], dtype=np.float64))
            except Exception:  # noqa: BLE001
                inten.append(np.zeros(int(keep.sum()), dtype=np.float64))
    return {
        "points": np.concatenate(pts) if pts else np.empty((0, 3)),
        "labels": np.concatenate(labs) if labs else np.empty(0, dtype=np.int64),
        "intensity": np.concatenate(inten) if inten else np.empty(0),
        "tile": path.stem,
        "header_points": total,
    }


def preprocess_tile(tile: dict, voxel_size_m: float = 0.5,
                    outlier_nb_neighbors: int = 20,
                    outlier_std_ratio: float = 2.0,
                    seed: int = SEED) -> dict:
    """SOR -> voxel downsample -> features. Returns processed arrays.

    Features (float32, per point): intensity01 (intensity/65535),
    height_above_ground (m), local_density (neighbours within 1 m),
    local_z_std (m). Labels and the vegetation mask (classes 1 + 5)
    are carried through unchanged.
    """
    from src.data.dataset_loader import VEGETATION_CLASS_IDS  # local import

    points, labels = tile["points"], tile["labels"]
    intensity = tile["intensity"]
    n_in = len(points)
    inliers = statistical_outlier_removal(points, outlier_nb_neighbors,
                                          outlier_std_ratio, seed=seed)
    points, labels, intensity = points[inliers], labels[inliers], intensity[inliers]
    n_after_sor = len(points)
    keep = voxel_downsample(points, voxel_size_m)
    points, labels, intensity = points[keep], labels[keep], intensity[keep]
    n_after_voxel = len(points)
    hag = height_above_ground(points, labels, ground_class=0, cell_size=10.0)
    density = local_density(points, radius=1.0)
    z_std = local_z_std(points, k=16)
    features = np.stack([
        np.clip(intensity / 65535.0, 0.0, 1.0),
        hag,
        density,
        z_std,
    ], axis=1).astype(np.float32)
    veg = np.isin(labels, sorted(VEGETATION_CLASS_IDS))
    return {
        "points": points.astype(np.float32),
        "labels": labels.astype(np.int64),
        "vegetation": veg,
        "features": features,
        "tile": tile["tile"],
        "n_input": n_in,
        "n_after_sor": n_after_sor,
        "n_after_voxel": n_after_voxel,
    }


def partition_spatial(points: np.ndarray, tile_size_m: float = 50.0,
                      min_points: int = 100) -> dict[tuple[int, int], np.ndarray]:
    """Partition points into square spatial tiles; returns cell -> indices.

    Cells with fewer than ``min_points`` points are dropped.
    """
    x_min, y_min = float(points[:, 0].min()), float(points[:, 1].min())
    ix = ((points[:, 0] - x_min) / tile_size_m).astype(int)
    iy = ((points[:, 1] - y_min) / tile_size_m).astype(int)
    out: dict[tuple[int, int], np.ndarray] = {}
    keys, inverse = np.unique(np.stack([ix, iy], axis=1), axis=0,
                              return_inverse=True)
    for i, key in enumerate(keys):
        idx = np.flatnonzero(inverse == i)
        if len(idx) >= min_points:
            out[(int(key[0]), int(key[1]))] = idx
    return out


def save_processed(processed: dict, out_dir: str | Path) -> Path:
    """Save a processed tile as a compressed .npz under ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{processed['tile']}_processed.npz"
    np.savez_compressed(
        path,
        points=processed["points"], labels=processed["labels"],
        vegetation=processed["vegetation"], features=processed["features"],
        tile=np.array(processed["tile"]),
        n_input=np.array(processed["n_input"]),
        n_after_sor=np.array(processed["n_after_sor"]),
        n_after_voxel=np.array(processed["n_after_voxel"]),
    )
    return path


def load_processed(path: str | Path) -> dict:
    """Load a processed .npz tile."""
    z = np.load(path, allow_pickle=False)
    return {
        "points": z["points"], "labels": z["labels"],
        "vegetation": z["vegetation"], "features": z["features"],
        "tile": str(z["tile"]),
        "n_input": int(z["n_input"]), "n_after_sor": int(z["n_after_sor"]),
        "n_after_voxel": int(z["n_after_voxel"]),
    }
