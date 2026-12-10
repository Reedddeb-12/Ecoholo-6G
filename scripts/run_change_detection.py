"""EcoHolo-6G Phase 1, Weeks 3-4 — synthetic change-detection driver.

Usage (from the project root):
    python scripts/run_change_detection.py --mode week3
    python scripts/run_change_detection.py --mode week4

SYNTHETIC CHANGE ONLY (see src/environmental_ai/change_detection.py):
controlled vegetation removal (60% of vegetation points inside two
declared 100x100 m patches, seed 42) on processed test tile(s).
Week 3: tile 5080_54400 only. Week 4: both test tiles (5080_54400,
5135_54430). Outputs per tile:
  data/synthetic/synthetic_<tile>_altered.npz (altered cloud)
  data/synthetic/synthetic_<tile>_change_mask.npz (exact GT mask)
  experiments/results/change_detection_<mode>_<tile>.csv (cell table)
and one metrics row per tile in experiments/results/experiment_metrics.csv
(task=change_detection_synthetic). Alignment error is 0.0 m by
construction (identical coordinates), so no region is excluded for
alignment; cells with <50 points in either observation are excluded
and reported, never flagged.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.data.preprocessing import load_processed  # noqa: E402
from src.environmental_ai.change_detection import (  # noqa: E402
    detect_change, evaluate_change_detection, ground_truth_cell_mask,
    make_synthetic_pair, save_synthetic_pair,
)
from src.environmental_ai.feature_extraction import cell_features  # noqa: E402
from src.evaluation.evaluation import append_metrics_row  # noqa: E402

PATCHES = [
    {"x_min": 150.0, "x_max": 250.0, "y_min": 150.0, "y_max": 250.0},
    {"x_min": 300.0, "x_max": 400.0, "y_min": 300.0, "y_max": 400.0},
]
REMOVAL_FRACTION = 0.6
TILES = {"week3": ["5080_54400"], "week4": ["5080_54400", "5135_54430"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["week3", "week4"], default="week3")
    ap.add_argument("--removal-fraction", type=float, default=REMOVAL_FRACTION)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(PROJECT_ROOT / "configs" / "preprocessing_config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    cd = cfg["change_detection"]
    grid_m = float(cfg["importance_map"]["grid_resolution_m"])
    results_dir = PROJECT_ROOT / "experiments" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_metrics = {}
    for stem in TILES[args.mode]:
        ts = time.time()
        proc = load_processed(PROJECT_ROOT / "data" / "processed"
                              / f"{stem}_processed.npz")
        result = make_synthetic_pair(proc, PATCHES,
                                     removal_fraction=args.removal_fraction,
                                     seed=args.seed)
        paths = save_synthetic_pair(
            result, PROJECT_ROOT / "data" / "synthetic",
            cell_features(proc["points"], proc["labels"], proc["vegetation"],
                          proc["features"], grid_resolution_m=grid_m))
        cells_b = cell_features(proc["points"], proc["labels"],
                                proc["vegetation"], proc["features"],
                                grid_resolution_m=grid_m)
        alt = result["altered"]
        cells_a = cell_features(alt["points"], alt["labels"], alt["vegetation"],
                                alt["features"], grid_resolution_m=grid_m)
        table = detect_change(
            cells_b, cells_a, grid_resolution_m=grid_m,
            min_points_per_region=int(cd["min_points_per_region"]),
            max_alignment_error_m=float(cd["max_alignment_error_m"]),
            score_threshold=float(cd.get("score_threshold", 3.0)),
            min_veg_fraction_drop=float(cd.get("min_veg_fraction_drop", 0.10)),
            alignment_error_m=0.0)
        gt = ground_truth_cell_mask(cells_b, PATCHES)
        # Align GT to the merged table's cell order.
        gt_map = {(int(r.cell_x), int(r.cell_y)): bool(g)
                  for r, g in zip(cells_b.itertuples(), gt)}
        gt_aligned = np.array([gt_map.get((int(r.cell_x), int(r.cell_y)), False)
                               for r in table.itertuples()])
        table["ground_truth_changed"] = gt_aligned
        metrics = evaluate_change_detection(
            table["flagged_change"].to_numpy(), gt_aligned,
            table["excluded"].to_numpy())
        metrics["tile"] = stem
        metrics["removal_fraction"] = args.removal_fraction
        metrics["n_removed_points"] = result["n_removed"]
        metrics["n_veg_in_patches"] = result["n_veg_in_patches"]
        metrics["seconds"] = round(time.time() - ts, 1)
        all_metrics[stem] = metrics
        table.to_csv(results_dir / f"change_detection_{args.mode}_{stem}.csv",
                     index=False)
        print(f"[{stem}] removed {result['n_removed']} veg pts "
              f"({result['n_veg_in_patches']} veg in patches); "
              f"cells={len(table)} changed_true={metrics['n_changed_true']} "
              f"flagged={metrics['n_flagged']} excluded={metrics['n_excluded']} "
              f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
              f"F1={metrics['f1']:.4f} IoU={metrics['iou']:.4f} "
              f"FP_rate_unchanged={metrics['false_positive_rate_unchanged']:.4f} "
              f"({metrics['seconds']}s)")
        row = {"experiment": f"{args.mode}_change_detection_{stem}",
               "task": "change_detection_synthetic",
               "split": f"synthetic pair, test tile {stem}",
               "n_points": int(len(proc["points"])),
               "precision_macro": round(metrics["precision"], 4),
               "recall_macro": round(metrics["recall"], 4),
               "f1_macro": round(metrics["f1"], 4),
               "iou_macro": round(metrics["iou"], 4),
               "accuracy": round(metrics["accuracy"], 4),
               "false_positive_rate_unchanged": round(
                   metrics["false_positive_rate_unchanged"], 4),
               "n_cells_evaluated": metrics["n_cells_evaluated"],
               "n_changed_true": metrics["n_changed_true"],
               "n_flagged": metrics["n_flagged"],
               "n_excluded": metrics["n_excluded"],
               "checkpoint": "", "seconds": metrics["seconds"]}
        append_metrics_row(results_dir / "experiment_metrics.csv", row)
    with open(results_dir / f"change_detection_{args.mode}_metrics.json", "w") as fh:
        json.dump(all_metrics, fh, indent=2, default=float)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
