"""EcoHolo-6G Phase 1, Week 3 — preprocessing driver.

Usage (from the project root):
    python scripts/preprocess_data.py [--target-points 400000] [--tiles all]
    python scripts/preprocess_data.py --tiles 5080_54435

Loads each DALES 2 tile as a uniform random subsample (seed 42),
runs SOR + voxel downsampling + feature extraction, and saves the
processed tile to data/processed/<tile>_processed.npz. Also writes
per-tile cell features (10 m grid) to data/processed/<tile>_cells.csv
and a run summary to experiments/logs/preprocess_log.txt.

Subsample note (honest): the six tiles hold 77,435,851 points; this
VM (4 CPUs, ~8 GB RAM) cannot hold a full tile as float64 arrays
alongside the KD-tree working set, so each tile is subsampled BEFORE
preprocessing. The exact per-tile input / post-SOR / post-voxel
counts are printed and saved in the .npz metadata.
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

from src.data.dataset_loader import list_tiles  # noqa: E402
from src.data.preprocessing import (  # noqa: E402
    load_tile_subsample, preprocess_tile, save_processed,
)
from src.environmental_ai.feature_extraction import cell_features, tile_summary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-points", type=int, default=400_000)
    ap.add_argument("--tiles", default="all",
                    help="'all' or comma-separated tile stems")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(PROJECT_ROOT / "configs" / "preprocessing_config.yaml") as fh:
        cfg = yaml.safe_load(fh)
    pp = cfg["preprocessing"]
    grid_m = float(cfg["importance_map"]["grid_resolution_m"])

    tiles = list_tiles()
    all_tiles = [(s, p) for s in ("train", "test") for p in tiles[s]]
    if args.tiles != "all":
        wanted = set(args.tiles.split(","))
        all_tiles = [(s, p) for s, p in all_tiles if p.stem in wanted]
    if not all_tiles:
        raise SystemExit("no matching tiles found under data/raw/dales2/")

    log_dir = PROJECT_ROOT / "experiments" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "preprocess_log.txt"
    t0 = time.time()
    summaries = []
    with open(log_path, "a") as log:
        log.write(f"\n=== preprocess run {time.strftime('%Y-%m-%d %H:%M:%S')} "
                  f"target_points={args.target_points} seed={args.seed} "
                  f"voxel={pp['voxel_size_m']}m ===\n")
        for split, path in all_tiles:
            ts = time.time()
            print(f"[{split}] {path.stem} ...", flush=True)
            tile = load_tile_subsample(path, args.target_points, seed=args.seed)
            proc = preprocess_tile(
                tile, voxel_size_m=float(pp["voxel_size_m"]),
                outlier_nb_neighbors=int(pp["outlier_nb_neighbors"]),
                outlier_std_ratio=float(pp["outlier_std_ratio"]),
                seed=args.seed)
            out = save_processed(proc, PROJECT_ROOT / "data" / "processed")
            cells = cell_features(proc["points"], proc["labels"],
                                  proc["vegetation"], proc["features"],
                                  grid_resolution_m=grid_m)
            cells["tile"] = proc["tile"]
            cells.to_csv(PROJECT_ROOT / "data" / "processed"
                         / f"{proc['tile']}_cells.csv", index=False)
            s = tile_summary(proc["points"], proc["labels"],
                             proc["vegetation"], proc["features"], proc["tile"])
            s.update({"split": split, "header_points": tile["header_points"],
                      "n_subsampled": proc["n_input"],
                      "n_after_sor": proc["n_after_sor"],
                      "n_after_voxel": proc["n_after_voxel"],
                      "n_cells_10m": int(len(cells)),
                      "seconds": round(time.time() - ts, 1)})
            summaries.append(s)
            line = (f"{proc['tile']} ({split}): header={tile['header_points']} "
                    f"subsampled={proc['n_input']} after_sor={proc['n_after_sor']} "
                    f"after_voxel={proc['n_after_voxel']} "
                    f"veg={s['veg_fraction']:.3f} cells={len(cells)} "
                    f"{time.time() - ts:.1f}s -> {out.name}")
            print("  " + line, flush=True)
            log.write(line + "\n")
        total = time.time() - t0
        log.write(f"total {total:.1f}s for {len(summaries)} tiles\n")
        print(f"total {total:.1f}s for {len(summaries)} tiles")
    with open(PROJECT_ROOT / "experiments" / "results"
              / "preprocess_summary.json", "w") as fh:
        json.dump(summaries, fh, indent=2, default=str)
    print("summary: experiments/results/preprocess_summary.json")


if __name__ == "__main__":
    main()
