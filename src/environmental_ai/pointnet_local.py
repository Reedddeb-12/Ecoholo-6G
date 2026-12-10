"""EcoHolo-6G Week 5 — local-neighbourhood PointNet (PointNet++-lite pilot).

Motivation (Week 5 error analysis): the Week 4 PointNet is effectively a
height classifier — vegetation below 0.5 m HAG is missed 99.2% of the
time, Habitat (buildings) is false-alarmed 29.2%, Car 49.2%. A global
max-pool cannot see local geometry (planar wall vs scattered foliage),
so this pilot adds ONE local aggregation layer before the PointNet
backbone: for each point, its k=16 nearest neighbours in the block
(kNN in normalised xyz), a small MLP on [relative xyz, neighbour
features], max-pooled over neighbours, concatenated to the per-point
features. This is NOT full PointNet++ (no farthest-point sampling,
no multi-scale grouping, no set-abstraction hierarchy) and is named
honestly as a lite pilot. If the pilot does not beat PointNet at the
same block budget, it is reported as such and not adopted.

Input: same 7-channel blocks as vegetation_classifier.make_block.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.environmental_ai.vegetation_classifier import PointNetSeg, sample_blocks

K_NEIGHBOURS = 16
LOCAL_DIM = 32


class LocalPointNet(nn.Module):
    """PointNet backbone preceded by one kNN local-aggregation layer."""

    def __init__(self, in_channels: int = 7, num_classes: int = 2,
                 dropout: float = 0.3, k: int = K_NEIGHBOURS):
        super().__init__()
        self.k = k
        # Local MLP input: relative xyz (3) + neighbour's 7 channels = 10.
        self.local_mlp = nn.Sequential(
            nn.Conv2d(10, 32, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, LOCAL_DIM, 1), nn.BatchNorm2d(LOCAL_DIM), nn.ReLU(),
        )
        self.backbone = PointNetSeg(in_channels=in_channels + LOCAL_DIM,
                                    num_classes=num_classes, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 7, N); first 3 channels are block-normalised xyz.
        xyz = x[:, :3, :].transpose(1, 2)              # (B, N, 3)
        dist = torch.cdist(xyz, xyz)                   # (B, N, N)
        knn = dist.topk(self.k + 1, dim=2, largest=False).indices[:, :, 1:]  # (B, N, k)
        b, n, _ = knn.shape
        feats = x.permute(0, 2, 1)  # (B, N, 7)
        idx = knn.reshape(b, -1)    # (B, N*k)
        neigh = torch.gather(feats, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[1])
                             ).reshape(b, n, self.k, x.shape[1])  # (B, N, k, 7)
        rel = neigh[:, :, :, :3] - xyz.unsqueeze(2)    # (B, N, k, 3)
        local_in = torch.cat([rel, neigh], dim=-1).permute(0, 3, 1, 2)  # (B, 10, N, k)
        local = self.local_mlp(local_in).max(dim=3)[0]  # (B, 32, N)
        return self.backbone(torch.cat([x, local], dim=1))


def train_local(train_tiles, val_tiles, epochs=2, batch_size=8, lr=1e-3,
                weight_decay=1e-4, n_train_blocks=400, n_val_blocks=100,
                num_points=1024, dropout=0.3, seed=42, checkpoint_path=None):
    """Pilot training; returns (model, history, seconds_per_epoch)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    model = LocalPointNet(dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    x_tr, y_tr = sample_blocks(train_tiles, n_train_blocks, num_points, seed)
    x_va, y_va = sample_blocks(val_tiles, n_val_blocks, num_points, seed + 1)
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "epoch_seconds": []}
    best_acc, best_state = 0.0, None
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = np.random.default_rng(seed + ep).permutation(len(x_tr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), batch_size):
            bidx = perm[i:i + batch_size]
            xb = torch.tensor(x_tr[bidx]).transpose(1, 2).to(device)
            yb = torch.tensor(y_tr[bidx]).to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        model.eval()
        vl, va, vn = 0.0, 0.0, 0
        with torch.no_grad():
            for i in range(0, len(x_va), batch_size):
                xb = torch.tensor(x_va[i:i + batch_size]).transpose(1, 2).to(device)
                yb = torch.tensor(y_va[i:i + batch_size]).to(device)
                out = model(xb)
                vl += float(F.cross_entropy(out, yb).item())
                va += float((out.argmax(1) == yb).float().mean().item())
                vn += 1
        sched.step()
        secs = time.time() - t0
        history["train_loss"].append(tot / max(nb, 1))
        history["val_loss"].append(vl / max(vn, 1))
        history["val_acc"].append(va / max(vn, 1))
        history["epoch_seconds"].append(round(secs, 1))
        if va / max(vn, 1) > best_acc:
            best_acc = va / max(vn, 1)
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep + 1}/{epochs} train_loss={tot / max(nb, 1):.4f} "
              f"val_loss={vl / max(vn, 1):.4f} val_acc={va / max(vn, 1):.4f} ({secs:.1f}s)", flush=True)
    if checkpoint_path is not None and best_state is not None:
        torch.save({"model": "local_pointnet", "state_dict": best_state,
                    "best_val_acc": best_acc, "history": history,
                    "epochs": epochs, "n_train_blocks": n_train_blocks,
                    "seed": seed}, checkpoint_path)
    return model, history, best_acc
