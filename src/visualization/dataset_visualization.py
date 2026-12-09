"""EcoHolo-6G Phase 1, Week 2 — representative-sample visualisations.

Produces, for one DALES 2 tile (default: the first downloaded train tile):

* top-down (XY) scatter coloured by semantic class;
* per-class point-count histogram (log scale);
* height (Z) distribution, overall and split by vegetation / non-vegetation.

Figures are saved as PNGs to ``experiments/figures/`` (paths relative to
the project root). Matplotlib only; the scatter is subsampled (seed 42)
so the figure stays readable and the script stays fast on CPU.

Usage:
    python -m src.visualization.dataset_visualization
    python -m src.visualization.dataset_visualization --tile data/raw/dales2/test/5080_54400.laz
    python -m src.visualization.dataset_visualization --tile <path> --max-points 100000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "experiments" / "figures"

# Fixed class palette (15 DALES 2 classes); vegetation greens stand out.
CLASS_COLORS: dict[int, str] = {
    0: "#8c8c8c",   # Ground — grey
    1: "#2ca02c",   # Vegetation — green
    2: "#1f77b4",   # Car — blue
    3: "#ff7f0e",   # Powerline — orange
    4: "#9467bd",   # Fence — purple
    5: "#006400",   # Tree — dark green
    6: "#17becf",   # Pick-up — cyan
    7: "#d62728",   # Van & Truck — red
    8: "#8c564b",   # Heavy-duty — brown
    9: "#e377c2",   # Utility pole — pink
    10: "#ff1493",  # Light pole — deep pink (distinct from grey Ground)
    11: "#bcbd22",  # Traffic pole — olive
    12: "#ff9896",  # Habitat — light red
    13: "#c5b0d5",  # Complex — light purple
    14: "#9edae5",  # Annex — light cyan
}

SEED = 42


def _class_names() -> dict[int, str]:
    from src.data.dataset_loader import CLASSES

    return CLASSES


def plot_topdown(points: np.ndarray, labels: np.ndarray, tile: str,
                 out_path: Path, max_points: int = 200_000,
                 seed: int = SEED) -> Path:
    """Top-down XY scatter coloured by class (subsampled, seed 42)."""
    rng = np.random.default_rng(seed)
    n = len(points)
    idx = np.arange(n)
    if n > max_points:
        idx = np.sort(rng.choice(n, size=max_points, replace=False))
    pts, lab = points[idx], labels[idx]
    fig, ax = plt.subplots(figsize=(8, 8))
    for cid in sorted(set(int(v) for v in np.unique(lab))):
        mask = lab == cid
        ax.scatter(pts[mask, 0], pts[mask, 1], s=0.5,
                   c=CLASS_COLORS.get(cid, "#000000"),
                   label=f"{cid} {_class_names().get(cid, '?')} "
                         f"({int(mask.sum()):,})", rasterized=True)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"DALES 2 tile {tile} — top-down view "
                 f"({len(idx):,} of {n:,} points)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(markerscale=6, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_class_histogram(labels: np.ndarray, tile: str,
                         out_path: Path) -> Path:
    """Per-class point counts (log scale) for one tile."""
    from src.data.dataset_loader import class_histogram

    hist = class_histogram(labels)
    ids = sorted(hist)
    counts = [hist[cid] for cid in ids]
    names = [f"{cid} {_class_names()[cid]}" for cid in ids]
    colors = [CLASS_COLORS.get(cid, "#000000") for cid in ids]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, counts, color=colors)
    ax.set_yscale("log")
    ax.set_ylabel("Points (log scale)")
    ax.set_title(f"DALES 2 tile {tile} — points per class "
                 f"(total {len(labels):,})")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    for bar, count in zip(ax.patches, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.1,
                f"{count:,}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_height_distribution(points: np.ndarray, labels: np.ndarray,
                             tile: str, out_path: Path) -> Path:
    """Height (Z) distribution: all points + vegetation vs. rest."""
    from src.data.dataset_loader import vegetation_mask

    z = points[:, 2]
    z_rel = z - np.min(z)
    veg = vegetation_mask(labels)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(z_rel, bins=60, color="#8c8c8c", alpha=0.6,
            label=f"all points (n={len(z):,})")
    if veg.any():
        ax.hist(z_rel[veg], bins=60, color="#2ca02c", alpha=0.7,
                label=f"vegetation + trees (n={int(veg.sum()):,})")
    ax.set_xlabel("Height above tile minimum (m)")
    ax.set_ylabel("Points")
    ax.set_title(f"DALES 2 tile {tile} — height distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def visualize_tile(tile_path: str | Path,
                   figures_dir: Path = DEFAULT_FIGURES_DIR,
                   max_points: int = 200_000) -> list[Path]:
    """Generate all three figures for one tile; returns the PNG paths."""
    from src.data.dataset_loader import load_tile

    tile_path = Path(tile_path)
    tile = load_tile(tile_path)
    stem = tile["tile"]
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_topdown(tile["points"], tile["labels"], stem,
                     figures_dir / f"dales2_{stem}_topdown.png",
                     max_points=max_points),
        plot_class_histogram(tile["labels"], stem,
                             figures_dir / f"dales2_{stem}_class_histogram.png"),
        plot_height_distribution(tile["points"], tile["labels"], stem,
                                 figures_dir / f"dales2_{stem}_height_distribution.png"),
    ]


def _default_tile() -> Path:
    train_dir = PROJECT_ROOT / "data" / "raw" / "dales2" / "train"
    tiles = sorted(train_dir.glob("*.la*"))
    if not tiles:
        raise FileNotFoundError(
            "no DALES 2 train tiles under data/raw/dales2/train; run "
            "scripts/download_data.py --datasets dales2 first")
    return tiles[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Visualise one DALES 2 tile.")
    parser.add_argument("--tile", type=Path, default=None,
                        help="tile .laz path (default: first train tile)")
    parser.add_argument("--figures-dir", type=Path,
                        default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--max-points", type=int, default=200_000,
                        help="subsample cap for the top-down scatter")
    args = parser.parse_args(argv)
    tile_path = args.tile or _default_tile()
    print(f"visualising {tile_path}")
    for png in visualize_tile(tile_path, args.figures_dir, args.max_points):
        print(f"  wrote {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
