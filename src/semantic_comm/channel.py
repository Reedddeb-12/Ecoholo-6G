"""EcoHolo-6G Week 8 — AWGN and Rayleigh fading channels (report §6.5, §9 Stage 5).

Channels operate on DeepJSCC latent symbols z (B, latent_dim, N) whose
average power is normalised to 1 per block by the encoder, so SNR in dB
maps directly to noise variance: sigma^2 = 10^(-SNR/10).

AWGN: y = z + n, n ~ N(0, sigma^2).
Rayleigh: y = h*z + n, h ~ CN(0,1) per symbol (independent Rayleigh
fading per channel symbol, no CSI at the receiver in this baseline —
the decoder sees the faded symbols as-is; equalisation is a stated
non-goal for Week 8). Noise variance is the same sigma^2, so AWGN vs
Rayleigh at the same SNR isolates the fading effect.

Also provided: link-budget helpers used by Weeks 8/11/12 — symbols per
block, bits per symbol (assumed 4 bits/symbol for a 16-QAM-equivalent
digital reference; DeepJSCC symbols are analogue, so the bitrate is
reported as an *equivalent* digital bitrate and labelled as such),
transmission time at a given bandwidth, and throughput.
"""
from __future__ import annotations

import numpy as np
import torch

BITS_PER_SYMBOL_EQUIV = 4  # 16-QAM-equivalent, for digital-reference bitrate only


def awgn(z: torch.Tensor, snr_db: float, generator=None) -> torch.Tensor:
    sigma = 10 ** (-snr_db / 20.0)
    noise = torch.randn(z.shape, generator=generator, device=z.device,
                        dtype=z.dtype) * sigma
    return z + noise


def rayleigh(z: torch.Tensor, snr_db: float, generator=None) -> torch.Tensor:
    sigma = 10 ** (-snr_db / 20.0)
    h_real = torch.randn(z.shape, generator=generator, device=z.device,
                         dtype=z.dtype) / np.sqrt(2.0)
    h_imag = torch.randn(z.shape, generator=generator, device=z.device,
                         dtype=z.dtype) / np.sqrt(2.0)
    # Complex fading applied to real symbols: y = |h| * z + n, with
    # |h| Rayleigh-distributed; phase is absorbed because the latent
    # symbols are real-valued (magnitude-only fading model).
    h_mag = torch.sqrt(h_real ** 2 + h_imag ** 2)
    noise = torch.randn(z.shape, generator=generator, device=z.device,
                        dtype=z.dtype) * sigma
    return h_mag * z + noise


def apply_channel(z: torch.Tensor, kind: str, snr_db: float,
                  generator=None) -> torch.Tensor:
    if kind == "awgn":
        return awgn(z, snr_db, generator)
    if kind == "rayleigh":
        return rayleigh(z, snr_db, generator)
    raise ValueError(f"unknown channel kind {kind!r}")


def link_numbers(latent_dim: int, n_points: int, bandwidth_hz: float,
                 snr_db: float) -> dict:
    """Equivalent-digital link numbers for one block at a given SNR.

    Symbols/block = latent_dim * n_points. Equivalent bits = symbols *
    4 (16-QAM-equivalent). Spectral efficiency is Shannon capacity
    log2(1+SNR) capped at 4 bits/s/Hz (the 16-QAM-equivalent ceiling);
    transmission time = bits / (bandwidth * spectral efficiency).
    These are model numbers for the simulated link, not measured radio
    numbers — labelled as such in every report that uses them.
    """
    symbols = latent_dim * n_points
    bits = symbols * BITS_PER_SYMBOL_EQUIV
    cap = min(float(np.log2(1 + 10 ** (snr_db / 10.0))), 4.0)
    t_tx = bits / (bandwidth_hz * cap) if cap > 0 else float("inf")
    return {"symbols_per_block": int(symbols), "equiv_bits_per_block": int(bits),
            "spectral_efficiency_bps_hz": round(cap, 3),
            "tx_time_s": float(t_tx),
            "throughput_bps": float(bits / t_tx) if t_tx > 0 else 0.0}
