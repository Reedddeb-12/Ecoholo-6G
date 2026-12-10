"""EcoHolo-6G Week 6 — importance maps for the TRAIN tiles.

The Week 4 importance maps exist only for the two test tiles, but the
DeepJSCC encoder must be TRAINED on train tiles with importance
weights. This script applies the exact Week 4 protocol (same synthetic
patches, 60% removal, seed 42, calibrated thresholds score > 2.0 /
drop > 0.05, high >= 0.45 / medium >= 0.30) to the 4 train tiles, using
the Week 4 classifier checkpoint for the vegetation-probability term.

Outputs per train tile:
  experiments/results/importance_map_train_<tile>.csv  (encoder input)
  data/synthetic/synthetic_<tile>_altered.npz + _change_mask.npz
  experiments/results/change_detection_train_<tile>.csv
All synthetic, labelled as such. Train-tile change results are NOT
evaluation results — they exist only to weight DeepJSCC training.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from scripts.build_importance_map import cell_veg_probability  # noqa: E402
from src.data.preprocessing import load_processed  # noqa: E402
from src.environmental_ai.change_detection import (  # noqa: E402
    detect_change, ground_truth_cell_mask, make_synthetic_pair,
    save_synthetic_pair)
from src.environmental_ai.feature_extraction import cell_features  # noqa: E402
from src.environmental_ai.importance_map import (  # noqa: E402
    build_importance_map, importance_counts)
from src.evaluation.evaluation import load_model  # noqa: E402

TRAIN_TILES = ["5080_54435", "5100_54495", "5110_54320", "5145_54480"]
PATCHES = [{"x_min": 150.0, "x_max": 250.0, "y_min": 150.0, "y_max": 250.0},
           {"x_min": 300.0, "x_max": 400.0, "y_min": 300.0, "y_max": 400.0}]


def main() -> None:
    with open(PROJECT_ROOT / "configs" / "preprocessing_config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    cd = cfg["change_detection"]
    grid_m = float(cfg["importance_map"]["grid_resolution_m"])
    model = load_model(PROJECT_ROOT / "experiments" / "checkpoints" / "pointnet_week4.pt")
    for stem in TRAIN_TILES:
        t0 = time.time()
        proc = load_processed(PROJECT_ROOT / "data" / "processed" / f"{stem}_processed.npz")
        result = make_synthetic_pair(proc, PATCHES, removal_fraction=0.6, seed=42)
        save_synthetic_pair(result, PROJECT_ROOT / "data" / "synthetic",
                            cell_features(proc["points"], proc["labels"], proc["vegetation"],
                                          proc["features"], grid_resolution_m=grid_m))
        cells_b = cell_features(proc["points"], proc["labels"], proc["vegetation"],
                                proc["features"], grid_resolution_m=grid_m)
        alt = result["altered"]
        cells_a = cell_features(alt["points"], alt["labels"], alt["vegetation"],
                                alt["features"], grid_resolution_m=grid_m)
        table = detect_change(cells_b, cells_a, grid_resolution_m=grid_m,
                              min_points_per_region=int(cd["min_points_per_region"]),
                              max_alignment_error_m=float(cd["max_alignment_error_m"]),
                              score_threshold=float(cd["score_threshold"]),
                              min_veg_fraction_drop=float(cd["min_veg_fraction_drop"]),
                              alignment_error_m=0.0)
        gt = ground_truth_cell_mask(cells_b, PATCHES)
        gt_map = {(int(r.cell_x), int(r.cell_y)): bool(g) for r, g in zip(cells_b.itertuples(), gt)}
        table["ground_truth_changed"] = np.array(
            [gt_map.get((int(r.cell_x), int(r.cell_y)), False) for r in table.itertuples()])
        table.to_csv(PROJECT_ROOT / "experiments" / "results" / f"change_detection_train_{stem}.csv", index=False)
        veg_prob = cell_veg_probability(model, proc, grid_m, seed=42)
        table = table.merge(veg_prob.rename("veg_probability"),
                            left_on=["cell_x", "cell_y"], right_index=True, how="left")
        imp = build_importance_map(table, veg_probability=table["veg_probability"],
                                   high_threshold=float(cd["high_importance_threshold"]),
                                   medium_threshold=float(cd["medium_importance_threshold"]))
        imp.to_csv(PROJECT_ROOT / "experiments" / "results" / f"importance_map_train_{stem}.csv", index=False)
        print(f"[{stem}] importance {importance_counts(imp)} "
              f"flagged={int(table['flagged_change'].sum())} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
