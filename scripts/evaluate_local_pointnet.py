"""EcoHolo-6G Week 5 — test-tile evaluation of the local PointNet pilot.

Usage (from the project root):
    python scripts/evaluate_local_pointnet.py --checkpoint experiments/checkpoints/pointnet_local_pilot.pt --experiment week5_local_pilot

Loads a LocalPointNet checkpoint and evaluates per-point vegetation
predictions on both test tiles with the same block protocol as
evaluate_model.py (1024-point blocks, seed 42), writing the same
metrics JSON/CSV rows so the numbers are directly comparable to
week3_pointnet / week4_pointnet.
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
import torch  # noqa: E402

from src.data.preprocessing import load_processed  # noqa: E402
from src.environmental_ai.pointnet_local import LocalPointNet  # noqa: E402
from src.environmental_ai.vegetation_classifier import make_block  # noqa: E402
from src.evaluation.evaluation import append_metrics_row  # noqa: E402
from src.evaluation.metrics import per_class_metrics  # noqa: E402

TEST_TILES = ["5080_54400", "5135_54430"]
CLASS_NAMES = ["non-vegetation", "vegetation"]


def predict_tile(model, proc, seed=42):
    rng = np.random.default_rng(seed)
    n = len(proc["points"])
    order = rng.permutation(n)
    preds = np.zeros(n, dtype=np.int64)
    for i in range(0, n, 1024):
        idx = order[i:i + 1024]
        if len(idx) < 1024:
            idx = np.concatenate([idx, rng.choice(n, 1024 - len(idx), replace=False)])
        x, _ = make_block(proc["points"], proc["features"], proc["vegetation"],
                          num_points=1024, rng=rng, indices=idx)
        with torch.no_grad():
            out = model(torch.tensor(x).unsqueeze(0).transpose(1, 2))
        p = out.argmax(1).numpy()[0]
        preds[idx[:len(order[i:i + 1024])]] = p[:len(order[i:i + 1024])]
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    t0 = time.time()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = LocalPointNet()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    all_true, all_pred, per_tile = [], [], {}
    for stem in TEST_TILES:
        proc = load_processed(PROJECT_ROOT / "data" / "processed" / f"{stem}_processed.npz")
        pred = predict_tile(model, proc, seed=args.seed)
        true = proc["vegetation"].astype(np.int64)
        all_true.append(true); all_pred.append(pred)
        m = per_class_metrics(true, pred, [0, 1], CLASS_NAMES)
        per_tile[stem] = m
        print(f"tile {stem}: n={len(true)} acc={m['macro']['accuracy']:.4f} "
              f"veg_f1={m['vegetation']['f1']:.4f} macro_f1={m['macro']['f1']:.4f}", flush=True)
    true = np.concatenate(all_true); pred = np.concatenate(all_pred)
    metrics = per_class_metrics(true, pred, [0, 1], CLASS_NAMES)
    elapsed = time.time() - t0
    print(f"experiment {args.experiment}: evaluated {len(true)} points in {elapsed:.1f}s")
    for name in CLASS_NAMES + ["macro"]:
        m = metrics[name]
        print(f"  {name}: precision={m['precision']:.4f} recall={m['recall']:.4f} "
              f"f1={m['f1']:.4f} iou={m['iou']:.4f} accuracy={m['accuracy']:.4f}")
    row = {"experiment": args.experiment, "task": "vegetation_classification",
           "split": "test (tiles 5080_54400, 5135_54430)", "n_points": len(true),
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
    append_metrics_row(PROJECT_ROOT / "experiments" / "results" / "experiment_metrics.csv", row)
    for stem, m in per_tile.items():
        trow = dict(row)
        trow["experiment"] = f"{args.experiment}_{stem}"
        trow["split"] = f"test tile {stem}"
        trow["n_points"] = int(len(load_processed(PROJECT_ROOT / "data" / "processed" / f"{stem}_processed.npz")["points"]))
        for k in ("precision", "recall", "f1", "iou"):
            trow[f"{k}_macro"] = round(m["macro"][k], 4)
        trow["accuracy"] = round(m["macro"]["accuracy"], 4)
        for cls in ("vegetation", "non_vegetation"):
            src = cls.replace("_", "-") if cls == "non_vegetation" else cls
            for k in ("precision", "recall", "f1", "iou"):
                trow[f"{k}_{cls}"] = round(m[src][k], 4)
        append_metrics_row(PROJECT_ROOT / "experiments" / "results" / "experiment_metrics.csv", trow)
    detail = {"experiment": args.experiment, "metrics": metrics,
              "per_tile": per_tile, "seconds": round(elapsed, 1),
              "checkpoint": args.checkpoint}
    with open(PROJECT_ROOT / "experiments" / "results" / f"{args.experiment}_metrics.json", "w") as fh:
        json.dump(detail, fh, indent=2, default=float)
    print(f"metrics CSV + {args.experiment}_metrics.json written")


if __name__ == "__main__":
    main()
