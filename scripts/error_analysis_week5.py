"""EcoHolo-6G Week 5 — error analysis of the Week 4 classifier by original
DALES 2 class (15 classes) and by height-above-ground band.

Usage (from the project root):
    python scripts/error_analysis_week5.py --checkpoint experiments/checkpoints/pointnet_week4.pt

Predicts vegetation on both test tiles with the Week 4 checkpoint and
cross-tabulates errors against the original 15-class labels and against
height-above-ground bands. Writes
experiments/results/error_analysis_week5.json and prints the tables.
No retraining; seed 42.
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
from src.environmental_ai.vegetation_classifier import predict_points  # noqa: E402
from src.evaluation.evaluation import load_model  # noqa: E402

TEST_TILES = ["5080_54400", "5135_54430"]
CLASS_NAMES = {0: "Ground", 1: "Vegetation", 2: "Car", 3: "Powerline",
               4: "Fence", 5: "Tree", 6: "Pick-up", 7: "Van & Truck",
               8: "Heavy-duty", 9: "Utility pole", 10: "Light pole",
               11: "Traffic pole", 12: "Habitat", 13: "Complex", 14: "Annex"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    with open(PROJECT_ROOT / "configs" / "dataset_config.yaml") as fh:
        veg_ids = set(yaml.safe_load(fh)["datasets"]["primary"]["vegetation_class_ids"])
    t0 = time.time()
    model = load_model(args.checkpoint)
    per_class = {}
    hag_rows = []
    for stem in TEST_TILES:
        proc = load_processed(PROJECT_ROOT / "data" / "processed" / f"{stem}_processed.npz")
        pred, _ = predict_points(model, proc["points"], proc["features"], seed=args.seed)
        true_veg = proc["vegetation"].astype(bool)
        pred_veg = pred.astype(bool)
        labels = proc["labels"]
        # features cols: [intensity, height_above_ground_m, density, z_std]
        hag = proc["features"][:, 1]
        for c in sorted(set(labels.tolist())):
            m = labels == c
            is_veg = c in veg_ids
            err = int((pred_veg[m] != is_veg).sum()) if is_veg else int(pred_veg[m].sum())
            d = per_class.setdefault(int(c), {"class": CLASS_NAMES.get(int(c), str(c)),
                                              "n": 0, "errors": 0, "is_vegetation": bool(is_veg)})
            d["n"] += int(m.sum())
            d["errors"] += err
        # HAG bands for vegetation points only (miss rate) and non-veg (false-alarm rate)
        for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 40.0)]:
            band = (hag >= lo) & (hag < hi)
            v = band & true_veg
            nv = band & ~true_veg
            hag_rows.append({"tile": stem, "hag_m": f"{lo}-{hi}",
                             "veg_n": int(v.sum()),
                             "veg_miss_rate": round(float((~pred_veg[v]).mean()), 4) if v.sum() else None,
                             "nonveg_n": int(nv.sum()),
                             "nonveg_false_alarm_rate": round(float(pred_veg[nv].mean()), 4) if nv.sum() else None})
    for d in per_class.values():
        d["error_rate"] = round(d["errors"] / d["n"], 4) if d["n"] else None
    out = {"checkpoint": args.checkpoint, "seed": args.seed,
           "per_original_class": per_class, "hag_bands": hag_rows,
           "seconds": round(time.time() - t0, 1)}
    with open(PROJECT_ROOT / "experiments" / "results" / "error_analysis_week5.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"error analysis done in {out['seconds']}s")
    print(f"{'class':14s} {'n':>8s} {'errors':>8s} {'err_rate':>8s}")
    for c in sorted(per_class):
        d = per_class[c]
        print(f"{d['class']:14s} {d['n']:8d} {d['errors']:8d} {d['error_rate']:8.4f}")
    print("\nHAG bands (pooled over tiles):")
    for lo in ["0-0.5", "0.5-1.0", "1.0-2.0", "2.0-5.0", "5.0-40.0"]:
        rows = [r for r in hag_rows if r["hag_m"] == lo]
        vn = sum(r["veg_n"] for r in rows)
        vm = sum(r["veg_miss_rate"] * r["veg_n"] for r in rows if r["veg_miss_rate"] is not None) / vn if vn else 0
        nn = sum(r["nonveg_n"] for r in rows)
        fa = sum(r["nonveg_false_alarm_rate"] * r["nonveg_n"] for r in rows if r["nonveg_false_alarm_rate"] is not None) / nn if nn else 0
        print(f"  HAG {lo:>8s} m: veg n={vn:6d} miss={vm:.4f} | non-veg n={nn:6d} false-alarm={fa:.4f}")


if __name__ == "__main__":
    main()
