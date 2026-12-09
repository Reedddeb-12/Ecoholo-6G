"""EcoHolo-6G Phase 1, Week 2 — tests for the dataset loader and the
integrity checker.

Data-dependent tests use the Week 2 downloads under ``data/raw/`` and
skip (with a clear message) when a tile has not been downloaded; they
never fabricate data. Run from the project root:

    python -m pytest tests/test_dataset.py -v
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "dales2"
METADATA_CSV = PROJECT_ROOT / "research" / "dataset_metadata.csv"

from src.data import data_integrity_check as dic  # noqa: E402
from src.data import dataset_loader as loader  # noqa: E402


def _first_train_tile() -> Path | None:
    tiles = sorted((RAW_ROOT / "train").glob("*.la*")) if (
        RAW_ROOT / "train").exists() else []
    return tiles[0] if tiles else None


# --- loader: taxonomy -------------------------------------------------------

def test_classes_cover_15_dales2_labels():
    assert len(loader.CLASSES) == 15
    assert loader.CLASSES[1] == "Vegetation"
    assert loader.CLASSES[5] == "Tree"
    assert loader.CLASSES[0] == "Ground"


def test_vegetation_mask_groups_vegetation_and_trees():
    labels = np.array([0, 1, 2, 5, 12, 1, 5])
    mask = loader.vegetation_mask(labels)
    assert mask.tolist() == [False, True, False, True, False, True, True]


def test_class_histogram_counts_all_points():
    labels = np.array([0, 0, 1, 5, 5, 5, 14])
    hist = loader.class_histogram(labels)
    assert sum(hist.values()) == len(labels)
    assert hist[5] == 3
    assert hist[3] == 0


# --- loader: tile listing / splits (no data needed) -------------------------

def test_list_tiles_empty_without_data(tmp_path):
    assert loader.list_tiles(tmp_path) == {"train": [], "test": []}


def test_split_tiles_deterministic(tmp_path):
    (tmp_path / "train").mkdir()
    for name in ["a.laz", "b.laz", "c.laz", "d.laz"]:
        (tmp_path / "train" / name).touch()
    first = loader.split_tiles(tmp_path, n_val_tiles=1, seed=42)
    second = loader.split_tiles(tmp_path, n_val_tiles=1, seed=42)
    assert [p.name for p in first["train"]] == [p.name for p in second["train"]]
    assert [p.name for p in first["val"]] == [p.name for p in second["val"]]
    assert len(first["val"]) == 1
    assert len(first["train"]) == 3
    assert not (set(first["train"]) & set(first["val"]))


def test_load_split_rejects_unknown_split():
    with pytest.raises(ValueError, match="unknown split"):
        loader.load_split("bogus")


# --- loader: real tile (skipped if not downloaded) --------------------------

@pytest.mark.skipif(_first_train_tile() is None,
                    reason="no DALES 2 train tile downloaded")
def test_load_tile_returns_points_and_labels():
    tile = loader.load_tile(_first_train_tile())
    points, labels = tile["points"], tile["labels"]
    assert points.ndim == 2 and points.shape[1] == 3
    assert labels.shape == (len(points),)
    assert len(points) > 0
    assert set(np.unique(labels)).issubset(set(range(15)))
    assert np.isfinite(points).all()
    # Tile is 500 x 500 m; allow a small margin.
    assert points[:, 0].max() - points[:, 0].min() <= 600
    assert points[:, 1].max() - points[:, 1].min() <= 600


@pytest.mark.skipif(_first_train_tile() is None,
                    reason="no DALES 2 train tile downloaded")
def test_tile_point_count_matches_header():
    path = _first_train_tile()
    tile = loader.load_tile(path)
    assert loader.tile_point_count(path) == len(tile["points"])


@pytest.mark.skipif(_first_train_tile() is None,
                    reason="no DALES 2 train tile downloaded")
def test_load_split_concatenates_tiles():
    data = loader.load_split("train", n_val_tiles=1, seed=42,
                             max_points_per_tile=1000)
    assert data["points"].shape[1] == 3
    assert len(data["labels"]) == len(data["points"])
    assert len(data["tile_id"]) == len(data["points"])
    assert set(np.unique(data["tile_id"])) <= set(range(len(data["tiles"])))
    assert len(data["tiles"]) >= 1


# --- integrity checker: pure functions --------------------------------------

def test_check_magic_accepts_and_rejects(tmp_path):
    good = tmp_path / "a.las"
    good.write_bytes(b"LASF" + b"\x00" * 100)
    assert dic.check_magic(good) is None
    bad = tmp_path / "b.las"
    bad.write_bytes(b"NOPE" + b"\x00" * 100)
    assert dic.check_magic(bad) is not None


def test_check_file_detects_size_and_checksum_mismatch(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"hello world")
    problems = dic.check_file(path, expected_size=999)
    assert any("size mismatch" in p for p in problems)
    problems = dic.check_file(
        path, expected_size=11,
        expected_checksum="0" * 64, checksum_type="sha256")
    assert any("mismatch" in p for p in problems)
    ok = dic.check_file(
        path, expected_size=11,
        expected_checksum=hashlib.sha256(b"hello world").hexdigest(),
        checksum_type="sha256")
    assert ok == []


def test_check_file_missing():
    problems = dic.check_file(Path("/nonexistent/file.laz"))
    assert problems and problems[0].startswith("missing:")


def test_check_zip_ok_and_corrupt(tmp_path):
    import zipfile

    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("a.txt", "data")
    assert dic.check_zip(good) is None
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"PK\x03\x04garbagegarbage")
    assert dic.check_zip(bad) is not None


# --- integrity checker: metadata CSV (skipped if not downloaded) ------------

@pytest.mark.skipif(not METADATA_CSV.exists(),
                    reason="dataset_metadata.csv not created yet")
def test_metadata_csv_has_expected_columns():
    rows = dic.read_metadata(METADATA_CSV)
    assert rows, "metadata CSV is empty"
    expected = {"dataset", "split", "path", "format", "size_bytes",
                "points_or_rows", "checksum", "checksum_type",
                "acquisition_date", "licence", "source_url"}
    assert expected.issubset(rows[0].keys())
    for row in rows:
        assert row["dataset"] in ("dales2", "treesatai", "8ivfb",
                                  "semantickitti")
        assert row["checksum"], f"missing checksum for {row['path']}"


@pytest.mark.skipif(not METADATA_CSV.exists(),
                    reason="dataset_metadata.csv not created yet")
def test_metadata_files_pass_integrity_check():
    result = dic.check_metadata(METADATA_CSV, sample_load=True)
    assert not result["missing"], f"missing files: {result['missing']}"
    assert not result["failed"], f"failed files: {result['failed']}"
    assert result["ok"], "no files passed the integrity check"
