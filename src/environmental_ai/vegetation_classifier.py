"""EcoHolo-6G Phase 1, Week 3 — vegetation classifier (lightweight PointNet).

Choice (on evidence): PointNet, not PointNet++. PointNet++'s
hierarchical set-abstraction on 1024-point blocks is affordable, but
on this CPU-only VM (4 cores, ~8 GB RAM) the plain PointNet
per-point segmentation head trains in minutes and already separates
vegetation (canopy height / density / intensity structure) from
ground and buildings. PointNet++ remains the Week 5 upgrade path if
the PointNet numbers show a locality gap; the choice is recorded in
``research/environmental_analysis.md``.

Model: per-point MLP (in -> 64 -> 128 -> 256), global max-pool
feature broadcast back to each point, head (512 -> 256 -> 128 -> 2).
Input channels per point: block-normalised xyz (3) + intensity01,
height above ground, local density, local Z std-dev (4) = 7.

Training data are 1024-point blocks drawn uniformly at random from
the processed tiles of a split (seed 42). Splits are tile-level:
train tiles never overlap val/test tiles (Week 3: train = 3 tiles,
val = 5080_54435, test = 2 test tiles; Week 4: all 4 train tiles).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.pointcloud_utils import normalize_block

NUM_POINTS = 1024
IN_CHANNELS = 7


class PointNetSeg(nn.Module):
    """Lightweight PointNet for binary per-point segmentation."""

    def __init__(self, in_channels: int = IN_CHANNELS, num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(in_channels, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Conv1d(512, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(256, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(128, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, N)
        local = self.mlp1(x)                       # (B, 256, N)
        glob = local.max(dim=2, keepdim=True)[0]   # (B, 256, 1)
        glob = glob.expand(-1, -1, x.shape[2])     # (B, 256, N)
        return self.head(torch.cat([local, glob], dim=1))  # (B, 2, N)


def make_block(points: np.ndarray, features: np.ndarray,
               vegetation: np.ndarray, num_points: int = NUM_POINTS,
               rng: np.random.Generator | None = None,
               indices: np.ndarray | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """One training block: ``num_points`` random points, xyz normalised.

    Returns (X, y): X (num_points, 7) float32 [xyz_norm, intensity,
    height_above_ground, density, z_std], y (num_points,) int64 0/1.
    Density / z_std are log1p-scaled to keep them on a comparable scale.
    If ``indices`` is given, exactly those points are used (in order)
    instead of a random draw — used at inference so predictions map
    back to the right points.
    """
    rng = rng or np.random.default_rng(42)
    n = len(points)
    if indices is None:
        idx = rng.choice(n, size=num_points, replace=(n < num_points))
    else:
        idx = np.asarray(indices)
    xyz = normalize_block(points[idx].astype(np.float64))
    feats = features[idx].astype(np.float32).copy()
    feats[:, 2] = np.log1p(feats[:, 2])   # density
    feats[:, 3] = np.log1p(feats[:, 3])   # z_std
    feats[:, 1] = np.clip(feats[:, 1] / 30.0, 0.0, 1.5)  # height, ~30 m scale
    x = np.concatenate([xyz, feats], axis=1).astype(np.float32)
    return x, vegetation[idx].astype(np.int64)


def sample_blocks(processed_tiles: list[dict], n_blocks: int,
                  num_points: int = NUM_POINTS,
                  seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n_blocks`` blocks, tiles chosen uniformly at random."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n_blocks):
        tile = processed_tiles[int(rng.integers(len(processed_tiles)))]
        x, y = make_block(tile["points"], tile["features"],
                          tile["vegetation"], num_points, rng)
        xs.append(x)
        ys.append(y)
    return np.stack(xs), np.stack(ys)


def train_pointnet(train_tiles: list[dict], val_tiles: list[dict],
                   epochs: int = 12, batch_size: int = 16,
                   lr: float = 1e-3, weight_decay: float = 1e-4,
                   n_train_blocks: int = 800, n_val_blocks: int = 200,
                   num_points: int = NUM_POINTS, dropout: float = 0.3,
                   seed: int = 42, log_fn=print,
                   checkpoint_path=None) -> tuple[PointNetSeg, dict]:
    """Train on blocks from ``train_tiles``; validate on ``val_tiles``.

    Returns (model, history) with per-epoch train/val loss and val
    accuracy. Best-val-accuracy weights are kept (and saved if
    ``checkpoint_path`` is given). CPU only on this VM.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    device = torch.device("cpu")
    model = PointNetSeg(dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    log_fn(f"sampling {n_train_blocks} train / {n_val_blocks} val blocks "
           f"({num_points} pts each, seed {seed})")
    x_tr, y_tr = sample_blocks(train_tiles, n_train_blocks, num_points, seed)
    x_va, y_va = sample_blocks(val_tiles, n_val_blocks, num_points, seed + 1)
    xt = torch.from_numpy(x_tr).transpose(1, 2)
    yt = torch.from_numpy(y_tr)
    xv = torch.from_numpy(x_va).transpose(1, 2)
    yv = torch.from_numpy(y_va)
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc, best_state = -1.0, None
    n_batches = max(1, len(xt) // batch_size)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for b in range(n_batches):
            idx = perm[b * batch_size:(b + 1) * batch_size]
            opt.zero_grad()
            out = model(xt[idx])
            loss = loss_fn(out, yt[idx])
            loss.backward()
            opt.step()
            tot += float(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            val_loss, correct, total = 0.0, 0, 0
            for b in range(0, len(xv), batch_size):
                out = model(xv[b:b + batch_size])
                val_loss += float(loss_fn(out, yv[b:b + batch_size]).item())
                correct += int((out.argmax(1) == yv[b:b + batch_size]).sum())
                total += int(yv[b:b + batch_size].numel())
            val_loss /= max(1, (len(xv) + batch_size - 1) // batch_size)
            val_acc = correct / max(total, 1)
        history["train_loss"].append(tot / n_batches)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        log_fn(f"epoch {epoch + 1}/{epochs} train_loss={tot / n_batches:.4f} "
               f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    if checkpoint_path is not None:
        torch.save({"state_dict": model.state_dict(),
                    "history": history, "best_val_acc": best_acc,
                    "epochs": epochs, "batch_size": batch_size, "lr": lr,
                    "num_points": num_points, "seed": seed},
                   checkpoint_path)
        log_fn(f"checkpoint saved: {checkpoint_path} (best val acc {best_acc:.4f})")
    return model, history


@torch.no_grad()
def predict_points(model: PointNetSeg, points: np.ndarray,
                   features: np.ndarray, num_points: int = NUM_POINTS,
                   batch_size: int = 16, seed: int = 42
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Per-point vegetation prediction for a whole processed tile.

    Points are taken in shuffled order (seed 42) in 1024-point blocks,
    then restored to input order. Returns (pred_labels, veg_probability).
    """
    model.eval()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(points))
    preds = np.zeros(len(points), dtype=np.int64)
    probs = np.zeros(len(points), dtype=np.float32)
    for s in range(0, len(order), num_points * batch_size):
        chunk_idx = order[s:s + num_points * batch_size]
        blocks, block_idx = [], []
        for b in range(0, len(chunk_idx), num_points):
            idx = chunk_idx[b:b + num_points]
            if len(idx) < num_points:  # pad last partial block by resampling
                pad = rng.choice(idx, size=num_points - len(idx), replace=True)
                idx = np.concatenate([idx, pad])
            x, _ = make_block(points[idx], features[idx],
                              np.zeros(len(idx), dtype=bool), num_points, rng,
                              indices=np.arange(len(idx)))
            blocks.append(x)
            block_idx.append(idx)
        xb = torch.from_numpy(np.stack(blocks)).transpose(1, 2)
        logits = model(xb)
        p = torch.softmax(logits, dim=1)[:, 1, :].numpy()  # (B, N)
        for bi, idx in enumerate(block_idx):
            preds[idx] = (p[bi] >= 0.5).astype(np.int64)
            probs[idx] = p[bi].astype(np.float32)
    # preds/probs are filled at the points' original indices, so they
    # are already in input order; no inverse permutation is applied.
    return preds, probs
