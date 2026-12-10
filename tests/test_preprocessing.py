"""EcoHolo-6G Phase 1, Week 3 — preprocessing unit tests.

Covers the NumPy/SciPy fallback utilities and the preprocessing
pipeline on small synthetic clouds (no LAZ files needed, fast).
"""

import numpy as np
import pytest

from src.data.pointcloud_utils import (
    ground_height_grid,
    height_above_ground,
    local_density,
    local_z_std,
    normalize_block,
    statistical_outlier_removal,
    voxel_downsample,
)
from src.data.preprocessing import partition_spatial, preprocess_tile


def _cloud(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, size=(n, 3))
    pts[:, 2] = rng.uniform(0, 20, size=n)
    labels = np.zeros(n, dtype=np.int64)
    labels[::4] = 1  # vegetation every 4th point
    labels[::7] = 5  # trees
    return pts, labels, rng.uniform(0, 60000, size=n)


def test_voxel_downsample_reduces_points():
    pts, _, _ = _cloud()
    keep = voxel_downsample(pts, 5.0)
    assert 0 < len(keep) < len(pts)
    assert len(np.unique(keep)) == len(keep)


def test_voxel_downsample_empty():
    assert len(voxel_downsample(np.empty((0, 3)), 0.5)) == 0


def test_sor_removes_isolated_outlier():
    pts, _, _ = _cloud()
    pts = np.vstack([pts, [[500.0, 500.0, 500.0]]])
    mask = statistical_outlier_removal(pts, nb_neighbors=20, std_ratio=2.0)
    assert not mask[-1]  # the isolated far point is an outlier
    assert mask[:-1].mean() > 0.95  # almost everything else is kept


def test_ground_height_and_hag():
    pts, labels, _ = _cloud()
    grid, origin = ground_height_grid(pts, labels, cell_size=10.0)
    assert grid.shape == (10, 10)
    assert np.isfinite(grid).all()
    hag = height_above_ground(pts, labels, cell_size=10.0)
    assert len(hag) == len(pts)
    assert np.isfinite(hag).all()


def test_local_density_and_z_std():
    pts, _, _ = _cloud()
    d = local_density(pts, radius=5.0)
    assert len(d) == len(pts)
    assert (d >= 0).all()
    z = local_z_std(pts, k=8)
    assert len(z) == len(pts)
    assert (z >= 0).all()


def test_normalize_block_unit_scale():
    pts, _, _ = _cloud()
    out = normalize_block(pts)
    assert np.linalg.norm(out, axis=1).max() <= 1.0 + 1e-6
    assert abs(out.mean(axis=0)).max() < 1e-5


def test_preprocess_tile_end_to_end():
    pts, labels, inten = _cloud(n=5000)
    tile = {"points": pts, "labels": labels, "intensity": inten,
            "tile": "test_tile"}
    proc = preprocess_tile(tile, voxel_size_m=2.0)
    assert proc["points"].shape[1] == 3
    assert proc["features"].shape == (len(proc["points"]), 4)
    assert proc["vegetation"].dtype == bool
    assert proc["n_after_voxel"] <= proc["n_after_sor"] <= proc["n_input"]
    assert set(np.unique(proc["labels"])).issubset({0, 1, 5})
    assert proc["vegetation"].sum() == np.isin(proc["labels"], [1, 5]).sum()


def test_partition_spatial():
    pts, _, _ = _cloud(n=5000)
    parts = partition_spatial(pts, tile_size_m=50.0, min_points=100)
    assert len(parts) == 4  # 100x100 m cloud -> 2x2 cells of 50 m
    total = sum(len(v) for v in parts.values())
    assert total == len(pts)
