"""EcoHolo-6G Weeks 6-7 — DeepJSCC training driver.

Usage (from the project root):
    python scripts/train_deepjscc.py --variant semantic --fidelity high
    python scripts/train_deepjscc.py --variant nonsemantic --fidelity medium

Variants:
  semantic    — loss weighted by per-point cell importance (high 3.0,
                medium 2.0, low 1.0 from the train-tile importance maps);
                the model is trained at ONE fidelity level (its latent
                dim); run once per fidelity (high/medium/low).
  nonsemantic — identical architecture and budget, uniform loss
                weights, fixed medium fidelity (the report's baseline).

Training data: 256-point blocks sampled from the 4 train tiles
(seed 42). Per batch, the channel SNR is drawn uniformly from
{0, 5, 10, 15, 20} dB and the channel kind alternates AWGN/Rayleigh
per epoch parity, so both variants see the same channel distribution.
Checkpoints: experiments/checkpoints/deepjscc_<variant>_<fidelity>.pt;
logs: experiments/logs/train_deepjscc_<variant>_<fidelity>.json.
Config: configs/deepjscc_config.yaml (created by this script's first
run if absent — values below are the defaults actually used).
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
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from src.data.pointcloud_utils import normalize_block  # noqa: E402
from src.data.preprocessing import load_processed  # noqa: E402
from src.semantic_comm.channel import apply_channel  # noqa: E402
from src.semantic_comm.deepjscc import (  # noqa: E402
    BLOCK_POINTS, FIDELITY_DIMS, FIDELITY_WEIGHTS, DeepJSCC, chamfer_loss)

TRAIN_TILES = ["5080_54435", "5100_54495", "5110_54320", "5145_54480"]
SNR_TRAIN = [0, 5, 10, 15, 20]


def block_importance_levels(proc: dict, imp: pd.DataFrame, grid_m: float = 10.0):
    """Per-point importance level (0 low / 1 medium / 2 high) for a tile."""
    x_min, y_min = float(proc["points"][:, 0].min()), float(proc["points"][:, 1].min())
    ix = ((proc["points"][:, 0] - x_min) / grid_m).astype(int)
    iy = ((proc["points"][:, 1] - y_min) / grid_m).astype(int)
    lut = {(int(r.cell_x), int(r.cell_y)): r.priority for r in imp.itertuples()}
    lvl = np.array([{"low": 0, "medium": 1, "high": 2}.get(
        lut.get((int(a), int(b)), "low"), 0) for a, b in zip(ix, iy)])
    return lvl


def sample_block(proc: dict, levels: np.ndarray, rng, n_points: int = BLOCK_POINTS,
                 tree=None):
    """One 256-point block: returns (X (N,7), xyz_norm (N,3), weights (N,)).

    If ``tree`` (a cKDTree over the tile's XY coordinates) is given, the
    block is spatially LOCAL: 256 nearest neighbours of a random seed
    point — the deployment unit (a spatial region / cell neighbourhood).
    Otherwise the block is uniform-random scattered points. Week 6
    first trained on scattered blocks and found (in evaluation) that
    the model generalises poorly to local blocks (Chamfer 0.007 on
    scattered vs 0.14-0.25 on local at 10 dB AWGN), so training uses
    local blocks; scattered-block evaluation is kept as a secondary
    check and labelled as such.
    """
    if tree is not None:
        seed_pt = int(rng.integers(len(proc["points"])))
        _, idx = tree.query(proc["points"][seed_pt, :2], k=n_points)
        idx = np.asarray(idx)
    else:
        idx = rng.choice(len(proc["points"]), size=n_points, replace=False)
    xyz = normalize_block(proc["points"][idx].astype(np.float64))
    feats = proc["features"][idx].astype(np.float32).copy()
    feats[:, 2] = np.log1p(feats[:, 2])
    feats[:, 3] = np.log1p(feats[:, 3])
    feats[:, 1] = np.clip(feats[:, 1] / 30.0, 0.0, 1.5)
    x = np.concatenate([xyz, feats], axis=1).astype(np.float32)
    w = np.array([FIDELITY_WEIGHTS[("low", "medium", "high")[int(l)]] for l in levels[idx]],
                 dtype=np.float32)
    return x, xyz.astype(np.float32), w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["semantic", "nonsemantic"], required=True)
    ap.add_argument("--fidelity", choices=["high", "medium", "low"], default="medium")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--n-train-blocks", type=int, default=300)
    ap.add_argument("--n-val-blocks", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--block-mode", choices=["local", "random"], default="local")
    args = ap.parse_args()
    latent_dim = FIDELITY_DIMS[args.fidelity]
    rng = np.random.default_rng(42)
    tiles, levels = [], []
    for stem in TRAIN_TILES:
        proc = load_processed(PROJECT_ROOT / "data" / "processed" / f"{stem}_processed.npz")
        imp = pd.read_csv(PROJECT_ROOT / "experiments" / "results" / f"importance_map_train_{stem}.csv")
        tiles.append(proc)
        levels.append(block_importance_levels(proc, imp))
    torch.manual_seed(42)
    model = DeepJSCC(latent_dim=latent_dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    from scipy.spatial import cKDTree
    trees = [cKDTree(proc["points"][:, :2]) for proc in tiles] if args.block_mode == "local" else [None] * len(tiles)

    def make_set(n_blocks, seed):
        r = np.random.default_rng(seed)
        xs, ys, ws = [], [], []
        for _ in range(n_blocks):
            t = int(r.integers(len(tiles)))
            x, xyz, w = sample_block(tiles[t], levels[t], r, tree=trees[t])
            xs.append(x); ys.append(xyz); ws.append(w)
        return np.stack(xs), np.stack(ys), np.stack(ws)

    x_tr, y_tr, w_tr = make_set(args.n_train_blocks, 42)
    x_va, y_va, w_va = make_set(args.n_val_blocks, 43)
    history = {"train_loss": [], "val_chamfer": [], "epoch_seconds": []}
    best, best_state = float("inf"), None
    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        kind = "awgn" if ep % 2 == 0 else "rayleigh"
        perm = np.random.default_rng(42 + ep).permutation(len(x_tr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            xb = torch.tensor(x_tr[b]).transpose(1, 2)
            yb = torch.tensor(y_tr[b]).transpose(1, 2)
            wb = torch.tensor(w_tr[b]) if args.variant == "semantic" else None
            snr = float(SNR_TRAIN[int(np.random.default_rng(42 + ep * 100 + i).integers(len(SNR_TRAIN)))])
            opt.zero_grad()
            z = model.encoder(xb)
            z = apply_channel(z, kind, snr)
            pred = model.decoder(z)
            loss = chamfer_loss(pred, yb, wb)
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(x_va), args.batch_size):
                xb = torch.tensor(x_va[i:i + args.batch_size]).transpose(1, 2)
                yb = torch.tensor(y_va[i:i + args.batch_size]).transpose(1, 2)
                wb = torch.tensor(w_va[i:i + args.batch_size]) if args.variant == "semantic" else None
                z = apply_channel(model.encoder(xb), "awgn", 10.0)
                vl += float(chamfer_loss(model.decoder(z), yb, wb).item()); vn += 1
        sched.step()
        secs = time.time() - t0
        history["train_loss"].append(round(tot / max(nb, 1), 5))
        history["val_chamfer"].append(round(vl / max(vn, 1), 5))
        history["epoch_seconds"].append(round(secs, 1))
        if vl / max(vn, 1) < best:
            best = vl / max(vn, 1)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1}/{args.epochs} [{kind}] train_loss={tot / max(nb, 1):.5f} "
              f"val_chamfer={vl / max(vn, 1):.5f} ({secs:.1f}s)", flush=True)
    ckpt = PROJECT_ROOT / "experiments" / "checkpoints" / f"deepjscc_{args.variant}_{args.fidelity}.pt"
    torch.save({"model": "deepjscc", "variant": args.variant, "fidelity": args.fidelity,
                "block_mode": args.block_mode,
                "latent_dim": latent_dim, "state_dict": best_state,
                "best_val_chamfer": best, "history": history,
                "epochs": args.epochs, "n_train_blocks": args.n_train_blocks,
                "seed": 42}, ckpt)
    run = {"variant": args.variant, "fidelity": args.fidelity, "latent_dim": latent_dim,
           "block_mode": args.block_mode,
           "epochs": args.epochs, "n_train_blocks": args.n_train_blocks,
           "n_val_blocks": args.n_val_blocks, "batch_size": args.batch_size,
           "best_val_chamfer": best, "history": history, "seed": 42,
           "seconds": round(sum(history["epoch_seconds"]), 1)}
    with open(PROJECT_ROOT / "experiments" / "logs" / f"train_deepjscc_{args.variant}_{args.fidelity}.json", "w") as fh:
        json.dump(run, fh, indent=2)
    print(f"done; best val chamfer {best:.5f}; checkpoint {ckpt}")


if __name__ == "__main__":
    main()
