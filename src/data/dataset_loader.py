"""EcoHolo-6G Phase 1, Week 2 — DALES 2 dataset loader.

Loads DALES 2 (renovated DALES) aerial LiDAR tiles (``.laz``) with
``laspy`` and returns points + labels as NumPy arrays.

DALES 2 taxonomy (15 classes, from the dataset card
https://huggingface.co/datasets/mbendjilali/DALES-2):

    0 Ground       5 Tree         10 Light pole
    1 Vegetation   6 Pick-up      11 Traffic pole
    2 Car          7 Van & Truck  12 Habitat (building)
    3 Powerline    8 Heavy-duty   13 Complex (building)
    4 Fence        9 Utility pole 14 Annex (building)

The original DALES (Varney et al. 2020) had 8 classes with a single
``vegetation`` class; DALES 2 re-annotates the same geography and splits
vegetation into generic ``Vegetation`` (class 1, stuff) and ``Tree``
(class 5, instance). For the Week 3 vegetation-classification task the
two are grouped: see :data:`VEGETATION_CLASS_IDS` and
:func:`vegetation_mask`.

Split handling (see ``configs/dataset_config.yaml``): the release's own
train/test split (29 train tiles / 11 test tiles) is preserved, because
it is the published benchmark split. The validation split is carved out
of the *train* tiles only, deterministically with seed 42
(``n_val_tiles`` tiles). The ``train``/``val``/``test`` fractions in the
config therefore describe the intended use, not a re-split of the
release.

Only tiles present under ``data/raw/dales2/`` are visible to the loader;
the Week 2 documented subset is 4 train + 2 test tiles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import laspy
except ImportError:  # pragma: no cover - laspy is a hard requirement
    laspy = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "dales2"

# --- DALES 2 taxonomy -------------------------------------------------------

CLASSES: dict[int, str] = {
    0: "Ground",
    1: "Vegetation",
    2: "Car",
    3: "Powerline",
    4: "Fence",
    5: "Tree",
    6: "Pick-up",
    7: "Van & Truck",
    8: "Heavy-duty",
    9: "Utility pole",
    10: "Light pole",
    11: "Traffic pole",
    12: "Habitat",
    13: "Complex",
    14: "Annex",
}

# Vegetation in the environmental sense: generic vegetation + trees.
VEGETATION_CLASS_IDS = frozenset({1, 5})
# Non-vegetation classes that carry an environmental signal in the
# importance map (built structures / ground) are kept as-is; the binary
# vegetation task is vegetation vs. everything else.
UNKNOWN_CLASS_ID = 255  # laspy exposes unclassified points as 0; DALES 2
# has no explicit "unknown" class in the 15-class taxonomy.


# --- Tile loading -----------------------------------------------------------

def _require_laspy() -> None:
    if laspy is None:
        raise ImportError(
            "laspy is required to load DALES 2 tiles: "
            "pip install laspy lazrs")


def load_tile(path: str | Path) -> dict[str, np.ndarray]:
    """Load one DALES 2 ``.laz``/``.las`` tile.

    Returns a dict with:
    * ``points``     — (N, 3) float64 XYZ in the file's CRS (metres).
    * ``labels``     — (N,) int64 semantic class id (0-14).
    * ``intensity``  — (N,) float64 LiDAR intensity (if present, else zeros).
    * ``instance``   — (N,) int64 instance id, or None if the file has no
      instance dimension (DALES 2 stores it as an extra dimension).
    * ``tile``       — tile stem, e.g. ``"5080_54435"``.
    """
    _require_laspy()
    path = Path(path)
    with laspy.open(path) as fh:
        las = fh.read()
    points = np.vstack([las.x, las.y, las.z]).T.astype(np.float64)
    labels = np.asarray(las.classification, dtype=np.int64)
    try:
        intensity = np.asarray(las.intensity, dtype=np.float64)
    except Exception:  # noqa: BLE001 - dimension may be absent
        intensity = np.zeros(len(points), dtype=np.float64)
    instance = None
    # DALES 2 carries per-point instance ids as an extra dimension named
    # "instance" (name may vary by export; check all extra dimensions).
    for dim_name in las.point_format.dimension_names:
        if dim_name.lower() == "instance":
            instance = np.asarray(las[dim_name], dtype=np.int64)
            break
    return {
        "points": points,
        "labels": labels,
        "intensity": intensity,
        "instance": instance,
        "tile": path.stem,
    }


def tile_point_count(path: str | Path) -> int:
    """Point count from the LAS header without loading the tile."""
    _require_laspy()
    with laspy.open(path) as fh:
        return int(fh.header.point_count)


def vegetation_mask(labels: np.ndarray) -> np.ndarray:
    """Boolean mask of vegetation points (Vegetation + Tree classes)."""
    return np.isin(labels, sorted(VEGETATION_CLASS_IDS))


def class_histogram(labels: np.ndarray) -> dict[int, int]:
    """Per-class point counts for the 15 DALES 2 classes."""
    counts = np.bincount(labels, minlength=len(CLASSES))
    return {cid: int(counts[cid]) for cid in sorted(CLASSES)}


# --- Split handling ---------------------------------------------------------

def list_tiles(raw_root: str | Path = DEFAULT_RAW_ROOT) -> dict[str, list[Path]]:
    """Tiles present on disk, grouped by the release split.

    Returns ``{"train": [...], "test": [...]}`` with paths sorted by name.
    """
    raw_root = Path(raw_root)
    out: dict[str, list[Path]] = {}
    for split in ("train", "test"):
        split_dir = raw_root / split
        if split_dir.is_dir():
            out[split] = sorted(split_dir.glob("*.la*"))
        else:
            out[split] = []
    return out


def split_tiles(raw_root: str | Path = DEFAULT_RAW_ROOT, n_val_tiles: int = 1,
                seed: int = 42) -> dict[str, list[Path]]:
    """Tile-level train/val/test split used by Week 3.

    The release test tiles are the test split. ``n_val_tiles`` tiles are
    carved deterministically (seed 42) from the *train* tiles present on
    disk as the validation split; the rest are the training split.
    """
    tiles = list_tiles(raw_root)
    rng = np.random.default_rng(seed)
    train_tiles = list(tiles["train"])
    val_idx = set(rng.choice(len(train_tiles), size=min(n_val_tiles,
                                                        len(train_tiles)),
                             replace=False).tolist()) if train_tiles else set()
    return {
        "train": [t for i, t in enumerate(train_tiles) if i not in val_idx],
        "val": [t for i, t in enumerate(train_tiles) if i in val_idx],
        "test": list(tiles["test"]),
    }


def load_split(split: str, raw_root: str | Path = DEFAULT_RAW_ROOT,
               n_val_tiles: int = 1, seed: int = 42,
               max_points_per_tile: int | None = None,
               subsample_seed: int = 42) -> dict[str, np.ndarray]:
    """Load a whole split, concatenated, as NumPy arrays.

    Returns ``points`` (N, 3), ``labels`` (N,), ``intensity`` (N,) and
    ``tile_id`` (N,) with the index of the source tile in the split's
    tile list. ``max_points_per_tile`` randomly subsamples each tile
    (seed 42) — use it when the full split does not fit in memory.
    ``instance`` is returned only if every loaded tile carries it.
    """
    splits = split_tiles(raw_root, n_val_tiles=n_val_tiles, seed=seed)
    if split not in splits:
        raise ValueError(f"unknown split {split!r}; expected one of "
                         f"{sorted(splits)}")
    tiles = splits[split]
    if not tiles:
        raise FileNotFoundError(
            f"no {split} tiles found under {raw_root}; run "
            "scripts/download_data.py --datasets dales2 first")
    rng = np.random.default_rng(subsample_seed)
    points, labels, intensity, tile_ids = [], [], [], []
    instances: list[np.ndarray] = []
    have_instance = True
    for tile_idx, tile_path in enumerate(tiles):
        tile = load_tile(tile_path)
        n = len(tile["points"])
        if max_points_per_tile is not None and n > max_points_per_tile:
            idx = rng.choice(n, size=max_points_per_tile, replace=False)
            idx = np.sort(idx)
        else:
            idx = np.arange(n)
        points.append(tile["points"][idx])
        labels.append(tile["labels"][idx])
        intensity.append(tile["intensity"][idx])
        tile_ids.append(np.full(len(idx), tile_idx, dtype=np.int64))
        if tile["instance"] is None:
            have_instance = False
        else:
            instances.append(tile["instance"][idx])
    out: dict[str, np.ndarray] = {
        "points": np.concatenate(points),
        "labels": np.concatenate(labels),
        "intensity": np.concatenate(intensity),
        "tile_id": np.concatenate(tile_ids),
        "tiles": np.array([t.stem for t in tiles]),
    }
    if have_instance:
        out["instance"] = np.concatenate(instances)
    return out


def load_all_tiles(raw_root: str | Path = DEFAULT_RAW_ROOT) -> Iterable[dict]:
    """Yield ``load_tile`` results for every tile on disk (train, test)."""
    tiles = list_tiles(raw_root)
    for split in ("train", "test"):
        for tile_path in tiles[split]:
            tile = load_tile(tile_path)
            tile["split"] = split
            yield tile
