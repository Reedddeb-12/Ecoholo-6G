# EcoHolo-6G — Week 3 Summary (Phase 1)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 3 of Phase 1 — preprocessing, environmental feature extraction, vegetation classification, synthetic change detection, importance map
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` — §6.2, §9 Stage 3, §13, §16. Followed; not changed.

## Completed tasks

1. **Preprocessing** (`src/data/preprocessing.py`, `src/data/pointcloud_utils.py`, `scripts/preprocess_data.py`): all 6 DALES 2 tiles loaded as 400k-point uniform random subsamples (seed 42), SOR (k=20, std 2.0), 0.5 m voxel downsampling, height-above-ground / density / Z-std features. Processed total 2,088,144 points. Open3D could not be installed (pip network failure, twice) — NumPy/SciPy fallback used, recorded in the config.
2. **Environmental feature extraction** (`src/environmental_ai/feature_extraction.py` + thin wrapper `environmental_feature_extraction.py`): per-10 m-cell features for all 6 tiles (`data/processed/*_cells.csv`).
3. **Vegetation classification** (`src/environmental_ai/vegetation_classifier.py`, `scripts/train_model.py`, `train.py`): lightweight PointNet (not PointNet++ — choice documented on evidence in `research/environmental_analysis.md` §1.3). Train 3 tiles / val 1 tile / test 2 tiles, tile-level splits. 12 epochs, 800 train + 200 val blocks of 1,024 points.
4. **Change detection — SYNTHETIC ONLY** (`src/environmental_ai/change_detection.py`, `scripts/run_change_detection.py`): 60% vegetation removal in two declared 100×100 m patches on test tile 5080_54400, seed 42, exact ground-truth mask, files under `data/synthetic/` named `synthetic_*`. Labelled synthetic in every output; never presented as real deforestation.
5. **Importance map** (`src/environmental_ai/importance_map.py`, `scripts/build_importance_map.py`): 10 m grid, high/medium/low, encoder-consumable CSV.
6. **Visualisation** (`visualize.py`): original / preprocessed clouds, classification, change map, importance map, training curves — 8 new figures in `experiments/figures/`.
7. **Evaluation module** (`src/evaluation/metrics.py`, `confusion_matrix.py`, `evaluation.py`, `scripts/evaluate_model.py`).
8. **Tests**: 16 new tests (`tests/test_preprocessing.py`, `test_features.py`, `test_metrics.py`); full suite **31 passed, 0 failed** (138.6 s), Week 2 tests still passing.
9. **Docs**: `research/environmental_analysis.md` (methods, results, limitations), `research/experiment_protocol.md` (exact reproducible protocol), this summary. Configs updated with actually-used values (`configs/preprocessing_config.yaml`, `configs/training_config.yaml`).

## Actual outputs (all numbers from real runs)

### Vegetation classification — test set, 692,394 points, 2 test tiles

| Metric | Vegetation | Non-vegetation | Macro |
|---|---|---|---|
| Precision | 0.8088 | 0.8992 | 0.8540 |
| Recall | 0.7599 | 0.9226 | 0.8412 |
| F1 | 0.7836 | 0.9107 | 0.8471 |
| IoU | 0.6442 | 0.8361 | 0.7401 |
| Overall accuracy | — | — | **0.8736** |

Per tile: 5080_54400 accuracy 0.8449 / macro F1 0.8128; 5135_54430 accuracy 0.9024 / macro F1 0.8818. Best val accuracy 0.8826 (epoch 4). Checkpoint: `experiments/checkpoints/pointnet_week3.pt`.

### Change detection (synthetic, tile 5080_54400, separate experiment)

Precision **1.0000**, recall **0.4371**, F1 **0.6083**, IoU **0.4371**, cell accuracy 0.9660; **false-positive rate on unchanged areas 0.0000** (0/2,349). 66 of 151 truly changed cells flagged; 13 cells excluded (< 50 points), none flagged; alignment error 0.0 m by construction, no region excluded or flagged for alignment. Recall is threshold-bound (see `environmental_analysis.md` §4: 44 of 85 missed cells could not cross the 0.10 drop threshold; the other 41 sat just below ChangeScore 3.0, median 2.7).

### Importance map (synthetic, tile 5080_54400)

**High 0, medium 13, low 2,500** of 2,513 cells. No cell reaches 0.7: max measured |Δ vegetation fraction| is 0.272, so the magnitude term caps at ~0.18. Threshold calibration is an open Week 4 item, not silently tuned.

### Real 2D check (TreeSatAI Sentinel-2, NOT 3D validation)

14 co-located multi-year pairs: mean |ΔNDVI| **0.0270**, max 0.0759, 0 pairs > 0.1 — the real 2D signal is stable at these unchanged forest locations. No 3D claim drawn from it.

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Preprocessing 6 tiles 82.0 s; training 898.3 s (~75 s/epoch); evaluation 21.1 s; change detection 3.3 s; importance map 14.5 s; visualisation ~43 s; TreeSatAI check 2.2 s; full test suite 138.6 s.

## Files created / changed

See `research/environmental_analysis.md` §8 for the full list. Key files: `src/data/{pointcloud_utils,preprocessing}.py`, `src/environmental_ai/{feature_extraction,vegetation_classifier,change_detection,importance_map}.py`, `src/evaluation/{metrics,confusion_matrix,evaluation}.py`, `scripts/{preprocess_data,train_model,evaluate_model,run_change_detection,build_importance_map,treesatai_2d_check}.py`, `train.py`, `visualize.py`, `tests/test_{preprocessing,features,metrics}.py`, `research/{environmental_analysis,experiment_protocol,week3_summary}.md`, `configs/{preprocessing,training}_config.yaml` (updated), `experiments/results/experiment_metrics.csv`, `experiments/checkpoints/pointnet_week3.pt`.

## Bugs found and fixed (recorded, not hidden)

1. `predict_points` applied an inverse permutation to predictions already in input order → first test evaluation scored accuracy 0.586 / macro F1 0.499. Fixed; corrected metrics are those in §Actual outputs.
2. `append_metrics_row` wrote each row's own column set → per-tile rows carried the pooled accuracy plus a trailing `accuracy_macro` column; change-detection rows had shifted columns. Fixed (fixed `METRICS_COLUMNS` order) and the CSV was rebuilt from the per-experiment JSON files; all 4 rows now have 24 columns and correct values.

## Unresolved problems / next steps (Week 4)

1. **Subsample, not full tiles** (2,088,144 of 77,435,851 points, 2.7%) — Week 4 trains on all 4 train tiles with the same documented sampling.
2. **Change-detection recall 0.44** — threshold-bound; Week 4 tests both test tiles and examines the ChangeScore/drop thresholds as an experiment, not a silent tweak.
3. **Importance thresholds uncalibrated** — no high-priority cells; Week 4 revisits thresholds vs removal fraction with the decision recorded.
4. **PointNet, not PointNet++** — Week 5 upgrade path if a locality gap is shown.
5. **Mild overfitting after epoch 4** — early stopping is a Week 4/5 item.
6. **8iVFB still not downloaded** (VM network block, Week 2) — optional, does not block Weeks 4–5. SensatUrban / SemanticKITTI velodyne still registration-gated.
7. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
