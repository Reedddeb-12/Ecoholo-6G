"""EcoHolo-6G Weeks 6-8 — DeepJSCC evaluation driver.

Usage (from the project root):
    python scripts/evaluate_deepjscc.py --snr 10 --channel awgn
    python scripts/evaluate_deepjscc.py --snr 5 --channel rayleigh --n-blocks 60

Evaluates on held-out 256-point blocks sampled from the two TEST tiles
(never used in DeepJSCC training). For each block, the majority
importance level (from the Week 4 test-tile importance maps) selects
the semantic model (high/medium/low latent dim); the non-semantic
baseline always uses its medium model on the same blocks. Metrics per
block: Chamfer distance, D1 PSNR, D2 PSNR (see deepjscc.chamfer_metrics;
peak = bounding-box diagonal of the true block). Writes
experiments/results/deepjscc_eval_<channel>_<snr>db.json and appends
rows to experiments/results/deepjscc_metrics.csv.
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

from scripts.train_deepjscc import block_importance_levels, sample_block  # noqa: E402
from src.data.preprocessing import load_processed  # noqa: E402
from src.semantic_comm.channel import apply_channel  # noqa: E402
from src.semantic_comm.deepjscc import DeepJSCC, FIDELITY_WEIGHTS, chamfer_metrics  # noqa: E402

TEST_TILES = ["5080_54400", "5135_54430"]


def load_model(variant, fidelity):
    ck = torch.load(PROJECT_ROOT / "experiments" / "checkpoints" / f"deepjscc_{variant}_{fidelity}.pt",
                    map_location="cpu", weights_only=False)
    m = DeepJSCC(latent_dim=ck["latent_dim"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--channel", choices=["awgn", "rayleigh"], default="awgn")
    ap.add_argument("--n-blocks", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["random", "stratified"], default="stratified",
                    help="random: uniform random blocks (majority level is almost "
                    "always low); stratified: blocks centred on a cell of each "
                    "importance level, so every fidelity level is actually exercised")
    args = ap.parse_args()
    t0 = time.time()
    models = {f: load_model("semantic", f) for f in ("high", "medium", "low")}
    base = load_model("nonsemantic", "medium")
    tiles, levels = [], []
    for stem in TEST_TILES:
        proc = load_processed(PROJECT_ROOT / "data" / "processed" / f"{stem}_processed.npz")
        imp = pd.read_csv(PROJECT_ROOT / "experiments" / "results" / f"importance_map_week4_{stem}.csv")
        tiles.append(proc)
        levels.append(block_importance_levels(proc, imp))
    rng = np.random.default_rng(args.seed)
    rows = []
    if args.mode == "stratified":
        from scipy.spatial import cKDTree
        from src.data.pointcloud_utils import normalize_block as _nb
        trees = [cKDTree(proc["points"][:, :2]) for proc in tiles]
        block_specs = []
        per_level = args.n_blocks // 3
        # levels array: 0 low / 1 medium / 2 high
        for lvl_name, want in (("high", 2), ("medium", 1), ("low", 0)):
            for _ in range(per_level):
                t = int(rng.integers(len(tiles)))
                cand = np.where(levels[t] == want)[0]
                seed_pt = int(rng.choice(cand))
                _, idx = trees[t].query(tiles[t]["points"][seed_pt, :2], k=256)
                block_specs.append((t, idx, lvl_name))
        for b, (t, idx, lvl) in enumerate(block_specs):
            proc = tiles[t]
            xyz = _nb(proc["points"][idx].astype(np.float64))
            feats = proc["features"][idx].astype(np.float32).copy()
            feats[:, 2] = np.log1p(feats[:, 2])
            feats[:, 3] = np.log1p(feats[:, 3])
            feats[:, 1] = np.clip(feats[:, 1] / 30.0, 0.0, 1.5)
            x = np.concatenate([xyz, feats], axis=1).astype(np.float32)
            xyz = xyz.astype(np.float32)
            w = np.array([FIDELITY_WEIGHTS[("low", "medium", "high")[int(v)]] for v in levels[t][idx]], dtype=np.float32)
            xb = torch.tensor(x).unsqueeze(0).transpose(1, 2)
            peak = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
            with torch.no_grad():
                for name, model in (("semantic", models[lvl]), ("nonsemantic", base)):
                    z = apply_channel(model.encoder(xb), args.channel, args.snr)
                    pred = model.decoder(z).squeeze(0).transpose(0, 1).numpy()
                    met = chamfer_metrics(pred, xyz, peak)
                    met.update({"variant": name, "fidelity": lvl if name == "semantic" else "medium",
                                "level": lvl, "block": b, "tile": TEST_TILES[t],
                                "channel": args.channel, "snr_db": args.snr,
                                "symbols_per_block": int(model.latent_dim * 256)})
                    rows.append(met)
    else:
        for b in range(args.n_blocks):
            t = int(rng.integers(len(tiles)))
            x, xyz, w = sample_block(tiles[t], levels[t], rng)
            # Majority importance level of the block's points, from the
            # per-point weights sample_block returns (3.0 high / 2.0
            # medium / 1.0 low).
            counts = {3.0: int((w == 3.0).sum()), 2.0: int((w == 2.0).sum()),
                      1.0: int((w == 1.0).sum())}
            lvl = {3.0: "high", 2.0: "medium", 1.0: "low"}[max(counts, key=counts.get)]
            xb = torch.tensor(x).unsqueeze(0).transpose(1, 2)
            peak = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
            with torch.no_grad():
                for name, model in (("semantic", models[lvl]), ("nonsemantic", base)):
                    z = apply_channel(model.encoder(xb), args.channel, args.snr)
                    pred = model.decoder(z).squeeze(0).transpose(0, 1).numpy()
                    met = chamfer_metrics(pred, xyz, peak)
                    met.update({"variant": name, "fidelity": lvl if name == "semantic" else "medium",
                                "level": lvl, "block": b, "tile": TEST_TILES[t],
                                "channel": args.channel, "snr_db": args.snr,
                                "symbols_per_block": int(model.latent_dim * 256)})
                    rows.append(met)
    df = pd.DataFrame(rows)
    summary = {}
    for (variant, lvl), g in df.groupby(["variant", "level"]):
        summary[f"{variant}_{lvl}"] = {
            "n_blocks": int(len(g)),
            "chamfer_mean": round(float(g["chamfer"].mean()), 5),
            "d1_psnr_db_mean": round(float(g["d1_psnr_db"].mean()), 2),
            "d2_psnr_db_mean": round(float(g["d2_psnr_db"].mean()), 2)}
    for variant, g in df.groupby("variant"):
        summary[f"{variant}_pooled"] = {
            "n_blocks": int(len(g)),
            "chamfer_mean": round(float(g["chamfer"].mean()), 5),
            "d1_psnr_db_mean": round(float(g["d1_psnr_db"].mean()), 2),
            "d2_psnr_db_mean": round(float(g["d2_psnr_db"].mean()), 2),
            "symbols_per_block_mean": round(float(g["symbols_per_block"].mean()), 1)}
    out = {"channel": args.channel, "snr_db": args.snr, "n_blocks": args.n_blocks,
           "seed": args.seed, "mode": args.mode,
           "seconds": round(time.time() - t0, 1), "summary": summary}
    outp = PROJECT_ROOT / "experiments" / "results" / f"deepjscc_eval_{args.mode}_{args.channel}_{int(args.snr)}db.json"
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=2)
    # Append to the shared metrics CSV (one row per variant x level).
    csvp = PROJECT_ROOT / "experiments" / "results" / "deepjscc_metrics.csv"
    recs = []
    for key, s in summary.items():
        variant, lvl = key.rsplit("_", 1) if not key.endswith("_pooled") else (key[:-7], "pooled")
        recs.append({"experiment": f"deepjscc_{args.mode}_{args.channel}_{int(args.snr)}db",
                     "variant": variant, "level": lvl, "channel": args.channel,
                     "snr_db": args.snr, **s})
    pd.DataFrame(recs).to_csv(csvp, mode="a", header=not csvp.exists(), index=False)
    print(f"DeepJSCC eval {args.channel} {args.snr}dB ({args.n_blocks} blocks, {out['seconds']}s)")
    for k, v in summary.items():
        print(f"  {k}: n={v['n_blocks']} chamfer={v['chamfer_mean']} "
              f"D1={v['d1_psnr_db_mean']}dB D2={v['d2_psnr_db_mean']}dB")


if __name__ == "__main__":
    main()
