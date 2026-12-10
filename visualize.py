"""EcoHolo-6G Phase 1, Week 3 — visualisation driver.

Usage (from the project root):
    python visualize.py --mode week3 [--checkpoint experiments/checkpoints/pointnet_week3.pt]
    python visualize.py --mode week4 [--checkpoint experiments/checkpoints/pointnet_week4.pt]

Saves to experiments/figures/ (matplotlib; no Open3D on this VM):
  pointcloud_original_<tile>.png   — raw subsample, top-down, by class
  pointcloud_preprocessed_<tile>.png — processed points, top-down, by class
  vegetation_classification_<mode>_<tile>.png — predicted veg vs non-veg
  change_map_<mode>_<tile>.png     — synthetic change map (flagged cells)
  loss_accuracy_<mode>.png         — training curves from the train log
Change/importance maps are labelled SYNTHETIC in every title.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.preprocessing import load_processed, load_tile_subsample  # noqa: E402
from src.environmental_ai.vegetation_classifier import predict_points  # noqa: E402
from src.evaluation.evaluation import load_model  # noqa: E402

TILES = {"week3": ["5080_54400"], "week4": ["5080_54400", "5135_54430"]}
CLASS_COLORS = {0: "#8c8c8c", 1: "#2ca02c", 5: "#1f6f1f"}


def scatter_topdown(points, values, path, title, cmap="tab20", s=0.5):
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(points[:, 0], points[:, 1], c=values, s=s, cmap=cmap)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, tile-local)")
    ax.set_ylabel("y (m, tile-local)")
    ax.set_title(title)
    fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["week3", "week4"], default="week3")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    figures = PROJECT_ROOT / "experiments" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    model = load_model(args.checkpoint) if args.checkpoint else None
    for stem in TILES[args.mode]:
        raw_path = None
        for split in ("train", "test"):
            cand = (PROJECT_ROOT / "data" / "raw" / "dales2" / split
                    / f"{stem}.laz")
            if cand.exists():
                raw_path = cand
                break
        proc = load_processed(PROJECT_ROOT / "data" / "processed"
                              / f"{stem}_processed.npz")
        # Original: a 50k-point raw subsample (plotting only).
        raw = load_tile_subsample(raw_path, 50_000, seed=args.seed)
        scatter_topdown(raw["points"], raw["labels"],
                        figures / f"pointcloud_original_{stem}.png",
                        f"Original point cloud — {stem} (50k-pt subsample, by class)")
        scatter_topdown(proc["points"], proc["labels"],
                        figures / f"pointcloud_preprocessed_{stem}.png",
                        f"Preprocessed point cloud — {stem} "
                        f"(n={len(proc['points'])}, SOR + 0.5 m voxel, by class)")
        if model is not None:
            pred, _ = predict_points(model, proc["points"], proc["features"],
                                     seed=args.seed)
            scatter_topdown(proc["points"], pred,
                            figures / f"vegetation_classification_{args.mode}_{stem}.png",
                            f"Vegetation classification — {stem} ({args.mode}, "
                            f"0=non-veg, 1=veg)", cmap="RdYlGn")
        # Change map (synthetic).
        change_csv = (PROJECT_ROOT / "experiments" / "results"
                      / f"change_detection_{args.mode}_{stem}.csv")
        if change_csv.exists():
            table = pd.read_csv(change_csv)
            pivot = table.pivot(index="cell_y", columns="cell_x",
                                values="flagged_change")
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.imshow(pivot.values.astype(float), origin="lower", cmap="Reds",
                      vmin=0, vmax=1)
            ax.set_title(f"Change map — {stem} ({args.mode}, SYNTHETIC change only)")
            ax.set_xlabel("cell_x (10 m)")
            ax.set_ylabel("cell_y (10 m)")
            fig.tight_layout()
            fig.savefig(figures / f"change_map_{args.mode}_{stem}.png", dpi=200)
            plt.close(fig)
        print(f"figures done for {stem}", flush=True)
    # Training curves.
    log_path = PROJECT_ROOT / "experiments" / "logs" / f"train_{args.mode}.json"
    if log_path.exists():
        run = json.loads(log_path.read_text())
        h = run["history"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(h["train_loss"], label="train loss")
        axes[0].plot(h["val_loss"], label="val loss")
        axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
        axes[0].legend(); axes[0].set_title("Loss")
        axes[1].plot(h["val_acc"], label="val acc", color="green")
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy")
        axes[1].legend(); axes[1].set_title("Validation accuracy")
        fig.suptitle(f"Training curves — {args.mode} PointNet")
        fig.tight_layout()
        fig.savefig(figures / f"loss_accuracy_{args.mode}.png", dpi=200)
        plt.close(fig)
    print("visualisation complete")


if __name__ == "__main__":
    main()
