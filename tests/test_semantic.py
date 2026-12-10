"""EcoHolo-6G Weeks 6-8 — tests for DeepJSCC, channels and link numbers.

Fast (no training, tiny tensors); seed 42 where randomness is used.
"""
import numpy as np
import torch

from src.semantic_comm.channel import apply_channel, link_numbers
from src.semantic_comm.deepjscc import (
    FIDELITY_DIMS, DeepJSCC, chamfer_loss, chamfer_metrics)


def test_fidelity_dims():
    assert FIDELITY_DIMS == {"high": 64, "medium": 32, "low": 16}


def test_encoder_power_normalisation():
    m = DeepJSCC(latent_dim=32)
    m.eval()
    x = torch.randn(4, 7, 256)
    with torch.no_grad():
        z = m.encoder(x)
    assert z.shape == (4, 32, 256)
    # Per-block average symbol power ~1 after normalisation.
    assert np.allclose(z.pow(2).mean(dim=(1, 2)).numpy(), 1.0, atol=1e-5)


def test_decoder_output_shape():
    m = DeepJSCC(latent_dim=16)
    m.eval()
    x = torch.randn(2, 7, 256)
    with torch.no_grad():
        pred, z = m(x)
    assert pred.shape == (2, 3, 256)
    assert z.shape == (2, 16, 256)


def test_chamfer_loss_zero_for_identical_clouds():
    xyz = torch.randn(2, 3, 64)
    # cdist of identical clouds is ~1e-7, not exact 0 (float32 rounding).
    assert float(chamfer_loss(xyz, xyz)) < 1e-6


def test_chamfer_metrics_identical_clouds():
    xyz = np.random.default_rng(42).normal(size=(256, 3))
    met = chamfer_metrics(xyz, xyz, peak=2.0)
    assert met["chamfer"] == 0.0
    assert met["mse"] == 0.0


def test_awgn_noise_grows_as_snr_falls():
    torch.manual_seed(42)
    z = torch.zeros(1, 32, 256)
    lo = apply_channel(z, "awgn", -5.0)
    hi = apply_channel(z, "awgn", 20.0)
    assert float(lo.pow(2).mean()) > float(hi.pow(2).mean())


def test_rayleigh_preserves_shape():
    z = torch.randn(2, 32, 256)
    assert apply_channel(z, "rayleigh", 10.0).shape == z.shape


def test_link_numbers_scale_with_latent_dim():
    lo = link_numbers(16, 256, 10_000_000, 10.0)
    hi = link_numbers(64, 256, 10_000_000, 10.0)
    assert hi["symbols_per_block"] == 4 * lo["symbols_per_block"]
    assert hi["tx_time_s"] == 4 * lo["tx_time_s"]
    assert lo["equiv_bits_per_block"] == 4096 * 4
