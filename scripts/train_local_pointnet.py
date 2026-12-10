"""EcoHolo-6G Week 5 — PointNet++-lite pilot driver.

Usage (from the project root):
    python scripts/train_local_pointnet.py [--epochs 4] [--n-train-blocks 400]
                                           [--n-val-blocks 100] [--batch-size 8]

Same tiles/sampling as Week 4 (train = all 4 train tiles, val = block-level
holdout from the train tiles, seed 42) so the pilot val accuracy is
comparable to the Week 4 PointNet val curve ONLY at the same block
budget — see research/week5_summary.md for the honest comparison.
Saves experiments/checkpoints/pointnet_local_pilot.pt and
experiments/logs/train_local_pilot.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml  # noqa: E402

from src.data.preprocessing import load_processed  # noqa: E402
from src.environmental_ai.pointnet_local import train_local  # noqa: E402

TRAIN_TILES = ["5080_54435", "5100_54495", "5110_54320", "5145_54480"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--n-train-blocks", type=int, default=400)
    ap.add_argument("--n-val-blocks", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    with open(PROJECT_ROOT / "configs" / "training_config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    tiles = [load_processed(PROJECT_ROOT / "data" / "processed" / f"{s}_processed.npz")
             for s in TRAIN_TILES]
    ckpt = PROJECT_ROOT / "experiments" / "checkpoints" / "pointnet_local_pilot.pt"
    t0 = time.time()
    print(f"pilot: epochs={args.epochs} train_blocks={args.n_train_blocks} "
          f"val_blocks={args.n_val_blocks} batch={args.batch_size}", flush=True)
    _, history, best = train_local(
        tiles, tiles, epochs=args.epochs, batch_size=args.batch_size,
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        n_train_blocks=args.n_train_blocks, n_val_blocks=args.n_val_blocks,
        num_points=int(cfg["model"]["num_points"]),
        dropout=float(cfg["model"]["dropout"]), seed=int(cfg["seed"]),
        checkpoint_path=ckpt)
    elapsed = time.time() - t0
    run = {"mode": "week5_local_pilot", "train_tiles": TRAIN_TILES,
           "epochs": args.epochs, "batch_size": args.batch_size,
           "n_train_blocks": args.n_train_blocks, "n_val_blocks": args.n_val_blocks,
           "best_val_acc": best, "history": history,
           "seconds": round(elapsed, 1)}
    with open(PROJECT_ROOT / "experiments" / "logs" / "train_local_pilot.json", "w") as fh:
        json.dump(run, fh, indent=2)
    print(f"pilot done in {elapsed:.1f}s; best val acc {best:.4f}; log: experiments/logs/train_local_pilot.json")


if __name__ == "__main__":
    main()
