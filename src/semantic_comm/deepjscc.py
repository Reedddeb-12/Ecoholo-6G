"""EcoHolo-6G Weeks 6-7 — importance-aware DeepJSCC encoder-decoder.

Design (project report §6.3, §9 Stage 4, §13). A point block of N=256
points, 7 channels per point (block-normalised xyz + intensity, height
above ground / 30, log1p density, log1p z-std — the same 7 channels as
the Week 3/4 classifier), is encoded per point to a latent vector of
``latent_dim`` channel symbols; the channel (AWGN / Rayleigh, in
``channel.py``) corrupts the symbols; the decoder reconstructs xyz per
point. Three fidelity levels, driven by the Week 4 importance map:

    high   -> latent_dim 64 symbols/point
    medium -> latent_dim 32 symbols/point
    low    -> latent_dim 16 symbols/point

Importance-aware (semantic) variant: the training loss weights each
point by the importance of its 10 m cell (high 3.0, medium 2.0, low
1.0) and each block is encoded at the fidelity of its majority cell
level. Non-semantic baseline: identical architecture and training
budget, uniform loss weights, and a FIXED medium fidelity for every
block (the comparison the report asks for: same architecture, no
importance weighting). Both variants are trained at the same SNR
distribution so the only difference is importance awareness.

Power normalisation: encoder outputs are normalised per block to unit
average symbol power before the channel, as in standard DeepJSCC.
Loss: symmetric Chamfer distance on reconstructed xyz (normalised
block coordinates), weighted per point in the semantic variant.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

FIDELITY_DIMS = {"high": 64, "medium": 32, "low": 16}
FIDELITY_WEIGHTS = {"high": 3.0, "medium": 2.0, "low": 1.0}
BLOCK_POINTS = 256
IN_CHANNELS = 7


class DeepJSCCEncoder(nn.Module):
    def __init__(self, in_channels: int = IN_CHANNELS, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, latent_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)  # (B, latent_dim, N)
        # Per-block average power normalisation (over symbols and points).
        p = z.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        return z / torch.sqrt(p)


class DeepJSCCDecoder(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(latent_dim, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 3, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)  # (B, 3, N) reconstructed normalised xyz


class DeepJSCC(nn.Module):
    """Encoder + channel hook + decoder for one fidelity level."""

    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = DeepJSCCEncoder(latent_dim=latent_dim)
        self.decoder = DeepJSCCDecoder(latent_dim=latent_dim)

    def forward(self, x: torch.Tensor, channel=None, snr_db: float = 10.0):
        z = self.encoder(x)
        if channel is not None:
            z = channel(z, snr_db)
        return self.decoder(z), z


def chamfer_loss(pred_xyz: torch.Tensor, true_xyz: torch.Tensor,
                 weights: torch.Tensor | None = None) -> torch.Tensor:
    """Symmetric Chamfer distance (mean squared nearest-neighbour distance).

    pred_xyz, true_xyz: (B, 3, N). weights: (B, N) per-point weights applied
    to the pred->true term (importance weighting); the true->pred term is
    unweighted so the decoder cannot ignore low-importance geometry
    entirely. Returns a scalar.
    """
    d = torch.cdist(pred_xyz.transpose(1, 2), true_xyz.transpose(1, 2))  # (B, N, N)
    d2 = d.pow(2)
    min_pred = d2.min(dim=2)[0]  # (B, N) pred -> true
    min_true = d2.min(dim=1)[0]  # (B, N) true -> pred
    if weights is not None:
        w = weights / weights.mean(dim=1, keepdim=True).clamp_min(1e-8)
        term_pred = (min_pred * w).mean()
    else:
        term_pred = min_pred.mean()
    return term_pred + min_true.mean()


def chamfer_metrics(pred_xyz: np.ndarray, true_xyz: np.ndarray,
                    peak: float) -> dict:
    """Chamfer distance, D1 PSNR and (approx.) D2 PSNR for one block pair.

    pred_xyz, true_xyz: (N, 3) numpy arrays in the same coordinates.
    D1 PSNR (MPEG-style): 10*log10(peak^2 / MSE) with MSE the mean
    squared point-to-point (nearest-neighbour) error, both directions
    averaged. D2 PSNR: point-to-plane error, with the reference plane
    normal at each true point estimated by PCA over its 8 nearest
    neighbours in the TRUE cloud (computed in numpy; eval only).
    peak: the coordinate range (bounding-box diagonal) of the true
    cloud — for normalised blocks this is ~2 (unit-sphere diameter),
    recorded per evaluation so PSNR values are comparable.
    """
    from scipy.spatial import cKDTree
    tree_t = cKDTree(true_xyz)
    tree_p = cKDTree(pred_xyz)
    d_pt, _ = tree_t.query(pred_xyz, k=1)   # pred -> true
    d_tp, idx_tp = tree_p.query(true_xyz, k=1)  # true -> pred
    mse = float(0.5 * (np.mean(d_pt ** 2) + np.mean(d_tp ** 2)))
    cd = float(np.mean(d_pt ** 2) + np.mean(d_tp ** 2))
    d1 = float(10 * np.log10(peak ** 2 / mse)) if mse > 0 else float("inf")
    # D2: normals of the true cloud by local PCA (k=8 neighbours).
    _, idx = tree_t.query(true_xyz, k=9)
    d2_err = []
    for i in range(len(true_xyz)):
        nb = true_xyz[idx[i][1:]] - true_xyz[i]
        _, _, vt = np.linalg.svd(nb, full_matrices=False)
        n = vt[-1]
        # error of the nearest predicted point, projected on the normal
        j = idx_tp[i]
        d2_err.append(float(np.dot(pred_xyz[j] - true_xyz[i], n) ** 2))
    mse2 = float(np.mean(d2_err))
    d2 = float(10 * np.log10(peak ** 2 / mse2)) if mse2 > 0 else float("inf")
    return {"chamfer": cd, "d1_psnr_db": d1, "d2_psnr_db": d2,
            "mse": mse, "mse_d2": mse2, "peak": float(peak)}
