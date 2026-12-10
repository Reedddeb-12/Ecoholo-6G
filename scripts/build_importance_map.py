"""EcoHolo-6G Phase 1, Weeks 3-4 — importance-map driver.

Usage (from the project root):
    python scripts/build_importance_map.py --mode week3 --checkpoint experiments/checkpoints/pointnet_week3.pt
    python scripts/build_importance_map.py --mode week4 --checkpoint experiments/checkpoints/pointnet_week4.pt

Builds the importance map from the change-detection cell tables of
the mode's tile(s), using the classifier's mean predicted vegetation
probability per cell as the classification component. Saves per tile:
  experiments/results/importance_map_<mode>_<tile>.csv
  experiments/figures/importance_map_<mode>_<tile>.png
and prints the high/medium/low cell counts. The CSV is the format the
later semantic encoder consumes (one row per 10 m cell: coordinates,
importance score, priority, components, is_synthetic=True).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.data.preprocessing import load_processed  # noqa: E402
from src.environmental_ai.importance_map import (  # noqa: E402
    build_importance_map, importance_counts,
)
from src.environmental_ai.vegetation_classifier import predict_points  # noqa: E402
from src.evaluation.evaluation import load_model  # noqa: E402

TILES = {"week3": ["5080_54400"], "week4": ["5080_54400", "5135_54430"]}


def cell_veg_probability(model, proc: dict, grid_m: float = 10.0,
                         seed: int = 42) -> pd.Series:
    """Mean predicted vegetation probability per 10 m cell."""
    _, prob = predict_points(model, proc["points"], proc["features"], seed=seed)
    x_min, y_min = float(proc["points"][:, 0].min()), float(proc["points"][:, 1].min())
    ix = ((proc["points"][:, 0] - x_min) / grid_m).astype(int)
    iy = ((proc["points"][:, 1] - y_min) / grid_m).astype(int)
    keys = list(zip(ix.tolist(), iy.tolist()))
    df = pd.DataFrame({"cell_x": ix, "cell_y": iy, "prob": prob})
    return df.groupby(["cell_x", "cell_y"])["prob"].mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["week3", "week4"], default="week3")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(PROJECT_ROOT / "configs" / "preprocessing_config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    im_cfg = cfg["importance_map"]
    cd_cfg = cfg["change_detection"]
    grid_m = float(im_cfg["grid_resolution_m"])
    results_dir = PROJECT_ROOT / "experiments" / "results"
    figures_dir = PROJECT_ROOT / "experiments" / "figures"
    t0 = time.time()
    model = load_model(args.checkpoint)
    for stem in TILES[args.mode]:
        table = pd.read_csv(results_dir / f"change_detection_{args.mode}_{stem}.csv")
        proc = load_processed(PROJECT_ROOT / "data" / "processed"
                              / f"{stem}_processed.npz")
        veg_prob = cell_veg_probability(model, proc, grid_m, seed=args.seed)
        table = table.merge(veg_prob.rename("veg_probability"),
                            left_on=["cell_x", "cell_y"], right_index=True,
                            how="left")
        imp = build_importance_map(
            table, veg_probability=table["veg_probability"],
            high_threshold=float(cd_cfg["high_importance_threshold"]),
            medium_threshold=float(cd_cfg["medium_importance_threshold"]))
        counts = importance_counts(imp)
        imp.to_csv(results_dir / f"importance_map_{args.mode}_{stem}.csv", index=False)
        # Figure: importance map heatmap.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pivot = imp.pivot(index="cell_y", columns="cell_x", values="importance_score")
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(pivot.values, origin="lower", cmap="YlOrRd", vmin=0, vmax=1)
        ax.set_title(f"Importance map — {stem} ({args.mode}, SYNTHETIC change)")
        ax.set_xlabel("cell_x (10 m)"); ax.set_ylabel("cell_y (10 m)")
        fig.colorbar(im, ax=ax, label="importance score")
        fig.tight_layout()
        fig.savefig(figures_dir / f"importance_map_{args.mode}_{stem}.png", dpi=200)
        plt.close(fig)
        print(f"[{stem}] importance counts {counts} "
              f"({len(imp)} cells, {time.time() - t0:.1f}s total)")


if __name__ == "__main__":
    main()
