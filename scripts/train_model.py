"""EcoHolo-6G Phase 1, Weeks 3-4 — vegetation-classifier training driver.

Usage (from the project root):
    python scripts/train_model.py [--mode week3|week4] [--epochs 12]
                                  [--n-train-blocks 800] [--n-val-blocks 200]

Week 3 mode: train = 3 train tiles (5080_54435 carved out as val),
val = 5080_54435, test = 2 test tiles (evaluation is a separate step,
scripts/evaluate_model.py). Week 4 mode: train = ALL 4 train tiles,
val = 200 blocks held out at block level from the train tiles
(documented limitation: block-level, not tile-level, holdout; the
test tiles remain untouched for the final evaluation).

Saves the checkpoint to experiments/checkpoints/pointnet_<mode>.pt
and the training history (loss/accuracy curves) to
experiments/logs/train_<mode>.json. Config values come from
configs/training_config.yaml; CLI flags override and are recorded
in the log so the run is reproducible.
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
from src.environmental_ai.vegetation_classifier import train_pointnet  # noqa: E402

TRAIN_TILES_WEEK3 = ["5100_54495", "5110_54320", "5145_54480"]
VAL_TILE_WEEK3 = "5080_54435"
TRAIN_TILES_WEEK4 = ["5080_54435", "5100_54495", "5110_54320", "5145_54480"]
TEST_TILES = ["5080_54400", "5135_54430"]


def load_tiles(stems: list[str]) -> list[dict]:
    out = []
    for stem in stems:
        p = PROJECT_ROOT / "data" / "processed" / f"{stem}_processed.npz"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} missing — run scripts/preprocess_data.py first")
        out.append(load_processed(p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["week3", "week4"], default="week3")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--n-train-blocks", type=int, default=None)
    ap.add_argument("--n-val-blocks", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    with open(PROJECT_ROOT / "configs" / "training_config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    tr = cfg["training"]
    model_cfg = cfg["model"]
    # Week 3 runs 12 epochs (time-boxed CPU run); the config's 30 is the
    # full-budget value for a GPU run. The value actually used is
    # recorded here and in the checkpoint.
    epochs = args.epochs if args.epochs is not None else 12
    n_train = args.n_train_blocks if args.n_train_blocks is not None else 800
    n_val = args.n_val_blocks if args.n_val_blocks is not None else 200
    batch = args.batch_size if args.batch_size is not None else int(tr["batch_size"])

    t0 = time.time()
    if args.mode == "week3":
        train_tiles = load_tiles(TRAIN_TILES_WEEK3)
        val_tiles = load_tiles([VAL_TILE_WEEK3])
    else:
        train_tiles = load_tiles(TRAIN_TILES_WEEK4)
        # Block-level holdout from the train tiles (see module docstring).
        val_tiles = train_tiles
    ckpt = (PROJECT_ROOT / "experiments" / "checkpoints"
            / f"pointnet_{args.mode}.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    print(f"mode={args.mode} train_tiles={[t['tile'] for t in train_tiles]} "
          f"val_tiles={[t['tile'] for t in val_tiles]} epochs={epochs} "
          f"train_blocks={n_train} val_blocks={n_val} batch={batch}", flush=True)
    model, history = train_pointnet(
        train_tiles, val_tiles, epochs=epochs, batch_size=batch,
        lr=float(tr["learning_rate"]), weight_decay=float(tr["weight_decay"]),
        n_train_blocks=n_train, n_val_blocks=n_val,
        num_points=int(model_cfg["num_points"]),
        dropout=float(model_cfg["dropout"]), seed=int(cfg["seed"]),
        checkpoint_path=ckpt)
    elapsed = time.time() - t0
    run = {"mode": args.mode,
           "train_tiles": [t["tile"] for t in train_tiles],
           "val_tiles": [t["tile"] for t in val_tiles],
           "epochs": epochs, "batch_size": batch,
           "n_train_blocks": n_train, "n_val_blocks": n_val,
           "num_points": int(model_cfg["num_points"]),
           "dropout": float(model_cfg["dropout"]),
           "lr": float(tr["learning_rate"]),
           "best_val_acc": max(history["val_acc"]),
           "history": history, "seconds": round(elapsed, 1),
           "checkpoint": str(ckpt)}
    log_path = PROJECT_ROOT / "experiments" / "logs" / f"train_{args.mode}.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as fh:
        json.dump(run, fh, indent=2)
    print(f"done in {elapsed:.1f}s; best val acc {max(history['val_acc']):.4f}; "
          f"log: {log_path}")


if __name__ == "__main__":
    main()
