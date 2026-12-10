"""EcoHolo-6G Phase 1, Weeks 3-4 — classifier evaluation driver.

Usage (from the project root):
    python scripts/evaluate_model.py --checkpoint experiments/checkpoints/pointnet_week3.pt --experiment week3_pointnet
    python scripts/evaluate_model.py --checkpoint experiments/checkpoints/pointnet_week4.pt --experiment week4_pointnet

Evaluates on the two test tiles (5080_54400, 5135_54430) as whole
processed tiles, writes per-class + macro metrics to
experiments/results/experiment_metrics.csv (one row per experiment,
plus one row per test tile), saves the confusion-matrix figure to
experiments/figures/, and writes the full per-tile metrics JSON to
experiments/results/<experiment>_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import load_processed  # noqa: E402
from src.evaluation.confusion_matrix import plot_confusion_matrix  # noqa: E402
from src.evaluation.evaluation import (  # noqa: E402
    CLASS_NAMES, append_metrics_row, evaluate_tiles, load_model,
)
from src.evaluation.metrics import confusion_matrix_array, per_class_metrics  # noqa: E402

TEST_TILES = ["5080_54400", "5135_54430"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    model = load_model(args.checkpoint)
    tiles = [load_processed(PROJECT_ROOT / "data" / "processed"
                            / f"{stem}_processed.npz") for stem in TEST_TILES]
    result = evaluate_tiles(model, tiles, seed=args.seed)
    metrics = result["metrics"]
    elapsed = time.time() - t0
    print(f"experiment {args.experiment}: evaluated "
          f"{metrics['macro']['n']} points in {elapsed:.1f}s")
    for name in CLASS_NAMES + ["macro"]:
        m = metrics[name]
        print(f"  {name}: precision={m['precision']:.4f} recall={m['recall']:.4f} "
              f"f1={m['f1']:.4f} iou={m['iou']:.4f} accuracy={m['accuracy']:.4f}")

    results_dir = PROJECT_ROOT / "experiments" / "results"
    figures_dir = PROJECT_ROOT / "experiments" / "figures"
    cm = result["confusion_matrix"]
    plot_confusion_matrix(cm, CLASS_NAMES,
                          figures_dir / f"confusion_matrix_{args.experiment}.png",
                          title=f"Confusion matrix — {args.experiment} (test tiles)")
    row = {"experiment": args.experiment, "task": "vegetation_classification",
           "split": "test (tiles 5080_54400, 5135_54430)",
           "n_points": metrics["macro"]["n"],
           "precision_macro": round(metrics["macro"]["precision"], 4),
           "recall_macro": round(metrics["macro"]["recall"], 4),
           "f1_macro": round(metrics["macro"]["f1"], 4),
           "iou_macro": round(metrics["macro"]["iou"], 4),
           "accuracy": round(metrics["macro"]["accuracy"], 4),
           "precision_vegetation": round(metrics["vegetation"]["precision"], 4),
           "recall_vegetation": round(metrics["vegetation"]["recall"], 4),
           "f1_vegetation": round(metrics["vegetation"]["f1"], 4),
           "iou_vegetation": round(metrics["vegetation"]["iou"], 4),
           "precision_non_vegetation": round(metrics["non-vegetation"]["precision"], 4),
           "recall_non_vegetation": round(metrics["non-vegetation"]["recall"], 4),
           "f1_non_vegetation": round(metrics["non-vegetation"]["f1"], 4),
           "iou_non_vegetation": round(metrics["non-vegetation"]["iou"], 4),
           "checkpoint": args.checkpoint, "seconds": round(elapsed, 1)}
    append_metrics_row(results_dir / "experiment_metrics.csv", row)
    # One row per test tile, same columns.
    for stem, m in result["per_tile"].items():
        trow = dict(row)
        trow["experiment"] = f"{args.experiment}_{stem}"
        trow["split"] = f"test tile {stem}"
        trow["n_points"] = m["macro"]["n"]
        for k in ("precision", "recall", "f1", "iou"):
            trow[f"{k}_macro"] = round(m["macro"][k], 4)
        trow["accuracy"] = round(m["macro"]["accuracy"], 4)
        for cls in ("vegetation", "non_vegetation"):
            src = cls.replace("_", "-") if cls == "non_vegetation" else cls
            for k in ("precision", "recall", "f1", "iou"):
                trow[f"{k}_{cls}"] = round(m[src][k], 4)
        append_metrics_row(results_dir / "experiment_metrics.csv", trow)
    detail = {"experiment": args.experiment, "metrics": metrics,
              "confusion_matrix": cm.tolist(), "labels": CLASS_NAMES,
              "per_tile": result["per_tile"], "seconds": round(elapsed, 1),
              "checkpoint": args.checkpoint}
    with open(results_dir / f"{args.experiment}_metrics.json", "w") as fh:
        json.dump(detail, fh, indent=2, default=float)
    print(f"metrics CSV + {args.experiment}_metrics.json written")


if __name__ == "__main__":
    main()
