"""EcoHolo-6G Week 12 — conventional point-cloud compression proxy.

G-PCC-STYLE PROXY (labelled as such — this is NOT the MPEG G-PCC
reference encoder, which is not installed on this VM). Voxel
quantisation of point coordinates: each 256-point local block is
quantised to a uniform voxel grid of 2**bits levels per axis over the
block's bounding box, points are reconstructed at voxel centres, and
Chamfer / D1 / D2 PSNR are measured against the original block exactly
as for DeepJSCC (same stratified test blocks, same metric code).
Bits: 3 * bits per point, plus LDPC overhead x1.25 (the report's
G-PCC+LDPC baseline). The proxy has no importance awareness and no
fidelity levels; it is evaluated at 8/10/12-bit operating points and
the 10-bit point is carried into the Week 12 comparison.

V-PCC is NOT measured here: no V-PCC encoder (projection + HEVC) is
available on this VM, and a fake V-PCC number would be fabrication.
The Week 12 table marks V-PCC as not measured.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from scripts.train_deepjscc import block_importance_levels  # noqa: E402
from src.data.pointcloud_utils import normalize_block  # noqa: E402
from src.data.preprocessing import load_processed  # noqa: E402
from src.semantic_comm.deepjscc import chamfer_metrics  # noqa: E402

TEST_TILES = ["5080_54400", "5135_54430"]
LDPC_OVERHEAD = 1.25


def quantise_block(xyz: np.ndarray, bits: int) -> np.ndarray:
    lo = xyz.min(axis=0)
    hi = xyz.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    levels = 2 ** bits - 1
    q = np.round((xyz - lo) / span * levels)
    return lo + (q + 0.5) / (levels + 1) * span


def main() -> None:
    rng = np.random.default_rng(42)
    tiles, levels = [], []
    for stem in TEST_TILES:
        proc = load_processed(PROJECT_ROOT / "data" / "processed" / f"{stem}_processed.npz")
        imp = pd.read_csv(PROJECT_ROOT / "experiments" / "results" / f"importance_map_week4_{stem}.csv")
        tiles.append(proc)
        levels.append(block_importance_levels(proc, imp))
    trees = [cKDTree(proc["points"][:, :2]) for proc in tiles]
    blocks = []
    for lvl_name, want in (("high", 2), ("medium", 1), ("low", 0)):
        for _ in range(20):
            t = int(rng.integers(len(tiles)))
            cand = np.where(levels[t] == want)[0]
            seed_pt = int(rng.choice(cand))
            _, idx = trees[t].query(tiles[t]["points"][seed_pt, :2], k=256)
            xyz = normalize_block(tiles[t]["points"][idx].astype(np.float64)).astype(np.float32)
            blocks.append((lvl_name, xyz))
    t0 = time.time()
    rows = []
    for bits in (8, 10, 12):
        for lvl, xyz in blocks:
            rec = quantise_block(xyz, bits)
            peak = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
            met = chamfer_metrics(rec, xyz, peak)
            met.update({"variant": "gpcc_proxy", "level": lvl, "bits": bits,
                        "bits_per_block": int(256 * 3 * bits * LDPC_OVERHEAD)})
            rows.append(met)
    df = pd.DataFrame(rows)
    summary = {}
    for (bits, lvl), g in df.groupby(["bits", "level"]):
        summary[f"{bits}bit_{lvl}"] = {"n_blocks": int(len(g)),
                                       "chamfer_mean": round(float(g["chamfer"].mean()), 5),
                                       "d1_psnr_db_mean": round(float(g["d1_psnr_db"].mean()), 2),
                                       "d2_psnr_db_mean": round(float(g["d2_psnr_db"].mean()), 2)}
    for bits, g in df.groupby("bits"):
        summary[f"{bits}bit_pooled"] = {"n_blocks": int(len(g)),
                                        "chamfer_mean": round(float(g["chamfer"].mean()), 5),
                                        "d1_psnr_db_mean": round(float(g["d1_psnr_db"].mean()), 2),
                                        "d2_psnr_db_mean": round(float(g["d2_psnr_db"].mean()), 2),
                                        "bits_per_block": int(256 * 3 * bits * LDPC_OVERHEAD)}
    out = {"seconds": round(time.time() - t0, 1), "n_blocks": len(blocks),
           "ldpc_overhead": LDPC_OVERHEAD, "summary": summary}
    with open(PROJECT_ROOT / "experiments" / "results" / "gpcc_proxy.json", "w") as fh:
        json.dump(out, fh, indent=2)
    for k, v in summary.items():
        print(f"  {k}: n={v['n_blocks']} chamfer={v['chamfer_mean']} "
              f"D1={v['d1_psnr_db_mean']}dB D2={v['d2_psnr_db_mean']}dB"
              + (f" bits/block={v['bits_per_block']}" if "bits_per_block" in v else ""))


if __name__ == "__main__":
    main()
