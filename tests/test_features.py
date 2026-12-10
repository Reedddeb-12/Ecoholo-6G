"""EcoHolo-6G Phase 1, Week 3 — feature-extraction unit tests."""

import numpy as np
import pandas as pd

from src.environmental_ai.feature_extraction import cell_features, tile_summary


def _proc(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, size=(n, 3))
    pts[:, 2] = rng.uniform(0, 20, size=n)
    labels = np.zeros(n, dtype=np.int64)
    labels[:1000] = 1
    labels[1000:1500] = 5
    veg = np.isin(labels, [1, 5])
    feats = np.column_stack([rng.random(n), rng.uniform(0, 15, n),
                             rng.uniform(0, 20, n), rng.uniform(0, 2, n)]
                            ).astype(np.float32)
    return pts, labels, veg, feats


def test_cell_features_cover_all_points():
    pts, labels, veg, feats = _proc()
    df = cell_features(pts, labels, veg, feats, grid_resolution_m=10.0)
    assert df["n_points"].sum() == len(pts)
    assert df["veg_points"].sum() == int(veg.sum())
    assert df["tree_points"].sum() == int((labels == 5).sum())
    assert ((df["veg_fraction"] >= 0) & (df["veg_fraction"] <= 1)).all()
    assert len(df) == 100  # 100x100 m at 10 m -> 10x10 cells


def test_cell_features_veg_fraction_known_cell():
    pts = np.array([[5., 5., 1.], [5., 5., 2.], [15., 5., 1.], [15., 5., 2.]])
    labels = np.array([1, 0, 5, 0])
    veg = np.array([True, False, True, False])
    feats = np.zeros((4, 4), dtype=np.float32)
    df = cell_features(pts, labels, veg, feats, grid_resolution_m=10.0)
    assert len(df) == 2
    assert set(df["veg_fraction"]) == {0.5}
    assert set(df["tree_fraction"]) == {0.0, 0.5}


def test_tile_summary_fractions():
    pts, labels, veg, feats = _proc()
    s = tile_summary(pts, labels, veg, feats, "t")
    assert s["n_points"] == len(pts)
    assert abs(s["veg_fraction"] - 1500 / 4000) < 1e-9
    assert abs(s["tree_fraction"] - 500 / 4000) < 1e-9
    assert s["class_histogram"][1] == 1000
    assert s["class_histogram"][5] == 500
