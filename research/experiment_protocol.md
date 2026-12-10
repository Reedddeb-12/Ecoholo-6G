# EcoHolo-6G — Week 3 Experiment Protocol (reproducible)

**Date:** 10 December 2026. **Seed: 42 everywhere.** CPU-only VM (4 cores, ~8 GB RAM), Python 3.12.3, torch 2.9.1+cpu, scipy 1.18.1, scikit-learn 1.10.0, laspy 2.7.0, matplotlib 3.11.2. Open3D NOT installed (pip network failure, twice) — NumPy/SciPy fallback in `src/data/pointcloud_utils.py`.

## 0. Environment

```bash
cd /home/hatch/workspace/goals/ecoholo-6g-phase-1-research-foundation/EcoHolo-6G
.venv/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install scipy scikit-learn tifffile
# open3d==0.19.0 install failed twice (network/connectivity error) — not installed
```

## 1. Preprocessing

```bash
.venv/bin/python scripts/preprocess_data.py
# defaults: --target-points 400000 --tiles all --seed 42
# config: configs/preprocessing_config.yaml (voxel 0.5 m, SOR k=20/std 2.0,
#   ground grid 10 m, spatial tiles 50 m, min 100 pts/tile)
```

Per tile: chunked laspy read (1M-pt chunks) keeping a uniform random 400k subsample → SOR → 0.5 m voxel → features [intensity01, height above ground, local density (1 m radius), local Z std-dev (k=16)]. Outputs: `data/processed/<tile>_processed.npz`, `data/processed/<tile>_cells.csv` (10 m grid), `experiments/results/preprocess_summary.json`, log `experiments/logs/preprocess_log.txt`. Realised counts: subsampled 399,186–399,804/tile; after SOR 381,828–386,351; after voxel 343,859–360,116; total 2,088,144 points.

## 2. Vegetation classification (Week 3)

```bash
.venv/bin/python scripts/train_model.py --mode week3
# train tiles 5100_54495, 5110_54320, 5145_54480; val tile 5080_54435
# 800 train / 200 val blocks x 1024 pts, batch 16, Adam lr 0.001,
# weight decay 1e-4, cosine, 12 epochs, dropout 0.3, seed 42
# -> experiments/checkpoints/pointnet_week3.pt, experiments/logs/train_week3.json

.venv/bin/python scripts/evaluate_model.py \
  --checkpoint experiments/checkpoints/pointnet_week3.pt \
  --experiment week3_pointnet
# test tiles 5080_54400, 5135_54430 (whole processed tiles, per-point)
# -> experiments/results/experiment_metrics.csv (rows week3_pointnet*),
#    experiments/results/week3_pointnet_metrics.json,
#    experiments/figures/confusion_matrix_week3_pointnet.png
```

Model: lightweight PointNet, `src/environmental_ai/vegetation_classifier.py` (per-point MLP 7→64→128→256, global max-pool broadcast, head 512→256→128→2). Input channels: block-normalised xyz + intensity01 + height/30 (clipped 0–1.5) + log1p density + log1p Z std-dev. Best-val-accuracy weights kept (epoch 4, val acc 0.8826).

## 3. Change detection — SYNTHETIC ONLY

```bash
.venv/bin/python scripts/run_change_detection.py --mode week3
# tile 5080_54400; two 100x100 m patches (x 150-250/y 150-250,
# x 300-400/y 300-400, tile-local); removal fraction 0.6; seed 42
# flag rule: ChangeScore > 3 AND delta veg fraction < -0.10
#   ChangeScore = |Δveg fraction| / sqrt(u_b^2 + u_a^2),
#   u = sqrt(p(1-p)/n) binomial SE; min 50 pts/region; alignment error 0.0 m
# -> data/synthetic/synthetic_5080_54400_altered.npz
#    data/synthetic/synthetic_5080_54400_change_mask.npz
#    experiments/results/change_detection_week3_5080_54400.csv
#    experiments/results/change_detection_week3_metrics.json
#    metrics CSV row week3_change_detection_5080_54400
```

Ground truth: cell is changed iff it overlaps a patch AND baseline vegetation fraction ≥ 0.05. Classification and change detection are separate experiments with separate metrics rows.

## 4. Importance map

```bash
.venv/bin/python scripts/build_importance_map.py --mode week3 \
  --checkpoint experiments/checkpoints/pointnet_week3.pt
# score = 0.4*|Δveg|/0.6 + 0.3*ChangeScore/10 + 0.2*mean pred veg prob
#         + 0.1*spatial extent; thresholds high >= 0.7, medium >= 0.4
# -> experiments/results/importance_map_week3_5080_54400.csv
#    experiments/figures/importance_map_week3_5080_54400.png
```

## 5. Visualisation

```bash
.venv/bin/python visualize.py --mode week3 \
  --checkpoint experiments/checkpoints/pointnet_week3.pt
# -> experiments/figures/pointcloud_{original,preprocessed}_5080_54400.png,
#    vegetation_classification_week3_5080_54400.png,
#    change_map_week3_5080_54400.png, loss_accuracy_week3.png
```

## 6. TreeSatAI 2D sanity check (real 2D signal only)

```bash
.venv/bin/python scripts/treesatai_2d_check.py
# co-located (same 10 m cell) samples with different YEAR in p.GeoJSON;
# mean NDVI from S2 60 m patches (bands B04/B08, documented order)
# -> experiments/results/treesatai_2d_check.csv
# This does NOT validate the 3D detector.
```

## 7. Tests

```bash
.venv/bin/python -m pytest tests/ -q
# 31 passed (15 Week 2 test_dataset.py + 16 new Week 3 tests)
```

## 8. Week 4 changes to this protocol

Week 4 (`--mode week4`): train on ALL 4 train tiles (val = 200 blocks held out at block level from the train tiles — documented limitation, not tile-level); change detection on BOTH test tiles; importance maps rebuilt from the Week 4 checkpoint. All other parameters identical unless the Week 4 summary says otherwise.
