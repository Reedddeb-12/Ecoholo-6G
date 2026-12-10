# EcoHolo-6G — Week 4 Summary (Weeks 4–5 block, first half)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 4 — full-split classifier training/evaluation, change detection on both test tiles, threshold calibration, refined importance map
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §6.2, §9 Stages 3, §13. Followed; not changed.

## Completed tasks

1. **Full-split classifier training** (`scripts/train_model.py --mode week4`, 12 epochs): train = ALL 4 train tiles (5080_54435, 5100_54495, 5110_54320, 5145_54480); val = 200 blocks held out at **block level** from the train tiles (documented limitation below — the test tiles remain untouched for the final evaluation). Same blocks as Week 3 (800 train / 200 val × 1,024 pts, batch 16, lr 0.001, seed 42).
2. **Classifier evaluation** (`scripts/evaluate_model.py`, checkpoint `pointnet_week4.pt`) on both test tiles as whole processed tiles.
3. **Change detection on BOTH test tiles** (`scripts/run_change_detection.py --mode week4`): same synthetic protocol as Week 3 (60% vegetation removal in two declared 100×100 m patches, seed 42, exact ground-truth mask), tile 5135_54430 added.
4. **Threshold calibration — the Week 3 open decision, decided here and documented, not silently tuned** (see §Threshold calibration). Detection thresholds and importance thresholds changed in `configs/preprocessing_config.yaml` with the rationale recorded in the config itself; `scripts/run_change_detection.py` now reads them from the config instead of using hardcoded defaults. Change detection and importance maps were **re-run** with the calibrated thresholds.
5. **Importance map refined** (`scripts/build_importance_map.py --mode week4`, checkpoint `pointnet_week4.pt`) from the Week 4 evaluated results, both test tiles.

## Actual outputs (all numbers from real runs)

### Vegetation classification — full split, test set 692,394 points, 2 test tiles

| Metric | Vegetation | Non-vegetation | Macro |
|---|---|---|---|
| Precision | 0.7861 | 0.9208 | 0.8534 |
| Recall | 0.8196 | 0.9039 | 0.8618 |
| F1 | 0.8025 | 0.9123 | 0.8574 |
| IoU | 0.6702 | 0.8387 | 0.7544 |
| **Overall accuracy** | — | — | **0.8785** |

Per test tile: 5080_54400 accuracy 0.8605 / macro F1 0.8358 / vegetation F1 0.7721; 5135_54430 accuracy 0.8966 / macro F1 0.8789 / vegetation F1 0.8327. Checkpoint: `experiments/checkpoints/pointnet_week4.pt`. Best val accuracy **0.9260** (epoch 11–12 of 12; val curve 0.8777, 0.8930, 0.8998, 0.8909, 0.9157, 0.9210, 0.9219, 0.9239, 0.9241, 0.9257, 0.9260, 0.9260).

**Week 3 → Week 4 (same test set, same sampling):** accuracy 0.8736 → **0.8785** (+0.49 pt); macro F1 0.8471 → **0.8574** (+1.03 pt); macro IoU 0.7401 → 0.7544; vegetation recall 0.7599 → **0.8196** (+6.0 pt) — the weak side improved — while vegetation precision fell 0.8088 → 0.7861 (more vegetation predicted, some of it wrong). The gain is modest and consistent with adding the fourth train tile (5080_54435, previously the val tile) to training.

**Honesty notes on this comparison.** (a) "Full split" means all six tiles are used with the sampling documented exactly: each tile a uniform random 400k-point subsample (seed 42), processed total 2,088,144 points out of 77,435,851 (2.7%) — **no 77M-point training run is claimed**. (b) The Week 4 val accuracy (0.9260) is **not comparable** to Week 3's (0.8826): Week 3 val was a held-out *tile*, Week 4 val is a block-level holdout from the train tiles, so same-tile blocks leak spatial context and inflate it. The test-tile numbers above are the honest comparison, and they moved only +0.49 pt. (c) Early stopping did not trigger and was not needed: unlike Week 3, val accuracy rose monotonically to the final epochs — the Week 3 plateau was a tile-level-val effect, not general overfitting.

### Change detection — SYNTHETIC only, both test tiles, CALIBRATED thresholds (score > 2.0, drop > 0.05)

| Tile | Changed (GT) | Flagged | TP | FP | FN | Excluded | Precision | Recall | F1 | IoU | Cell acc. | FP rate (unchanged) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5080_54400 | 151 | 118 | 118 | 0 | 33 | 13 | 1.0000 | 0.7815 | 0.8773 | 0.7815 | 0.9868 | 0.0000 (0/2,349) |
| 5135_54430 | 103 | 68 | 68 | 0 | 35 | 25 | 1.0000 | 0.6602 | 0.7953 | 0.6602 | 0.9860 | 0.0000 (0/2,390) |
| **Pooled** | **254** | **186** | **186** | **0** | **68** | **38** | **1.0000** | **0.7323** | **0.8455** | **0.7323** | — | **0.0000** |

Cell accuracies cross-checked against the CSVs: (118+2349)/2500 = 0.9868 and (68+2390)/2493 = 0.9860, matching `change_detection_week4_metrics.json`. Removal realised: 5,144/8,487 veg points (5080_54400), 6,289/10,410 (5135_54430). Alignment error 0.0 m by construction on both tiles — no region was excluded for alignment and none was wrongly flagged for it. Excluded cells (13 + 25, < 50 points) were never flagged on either tile.

**Uncertainty handling, as specified:** regions excluded by the < 50-point rule are reported and never flagged; alignment-error exclusion never triggered because the synthetic pair is perfectly registered by construction — that is a limitation of the synthetic experiment, not a tested capability.

### Importance map — refined, CALIBRATED thresholds (high ≥ 0.45, medium ≥ 0.30), both tiles

| Tile | High | Medium | Low | Total |
|---|---|---|---|---|
| 5080_54400 | 7 | 65 | 2,441 | 2,513 |
| 5135_54430 | 12 | 41 | 2,465 | 2,518 |
| **Total** | **19** | **106** | **4,906** | **5,031** |

High-priority cells now exist (19) — the Week 3 finding of zero high cells is resolved by calibration, not by changing the data. All 19 high cells are flagged changed cells; 2 unflagged cells on 5135_54430 score ≥ 0.30 (medium) via vegetation probability / magnitude without being flagged — the importance score is not a pure function of the detector flag, and that is by design (score formula §Threshold calibration). Files: `experiments/results/importance_map_week4_<tile>.csv` (+ figures).

## Threshold calibration (the Week 3 open decision — decided here)

**Detection thresholds — sweep.** All 24 combinations of ChangeScore threshold {1.0, 1.5, 2.0, 2.5, 3.0, 4.0} × |Δveg| drop threshold {0.05, 0.08, 0.10, 0.15} were evaluated on both Week 4 cell tables (file `experiments/results/threshold_sweep_week4.csv`, pooled `threshold_sweep_week4_pooled.csv`). Pooled F1: 0.6158 at the old (3.0, 0.10) → **0.8455 at (2.0, 0.05)** → 0.9099 at (1.0, 0.05).

**Decision: adopt (2.0, 0.05), reject (1.0, 0.05).** ChangeScore 1.0 is 1 combined binomial standard error — indistinguishable from sampling noise in any real (noisy-registration) setting — so the F1-maximum setting was rejected on principle, not adopted. **Critical caveat, recorded in the config and in `change_detection_week4_metrics.json`:** FP = 0 at **every** swept setting, because on this synthetic data Δveg outside the patches is exactly 0 by construction — the sweep measures recall only. Precision 1.0000 is therefore a construction artefact and must **not** be quoted as real-data detector precision; the FP/recall trade-off is unmeasurable until real temporal or noisy-registration data exist.

**Importance thresholds — distribution-based.** Measured score distribution under the old detection thresholds: flagged cells max 0.47–0.50, median 0.35–0.41; unflagged cells max 0.34–0.39, p99 0.20–0.23. The old 0.7 high threshold was unreachable at 60% removal (max |Δveg| 0.272 caps the magnitude term at ~0.18) and 0.4 sat inside the flagged distribution. **Decision: high 0.45, medium 0.30** — high sits at the top of the flagged distribution (9 of 113 flagged cells ≥ 0.45 under the old detection), medium sits between the flagged median and the unflagged p99. Both calibrations are tied to this synthetic experiment (60% removal, 10 m cells) and must be re-validated on real temporal data before any operational use. Score formula unchanged: 0.4·|Δveg|/0.6 + 0.3·ChangeScore/10 + 0.2·veg_probability + 0.1·spatial_extent.

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Training (Week 4, 12 epochs) **859.5 s** (~72 s/epoch); evaluation 22.4 s (692,394 pts); change detection 6.4 s total (3.2 s + 3.0 s, both tiles); importance maps 49.6 s total (incl. classifier inference); threshold sweep ~3 s (table recomputation, no retraining).

## Files created / changed

- `experiments/checkpoints/pointnet_week4.pt`, `experiments/logs/train_week4.json`
- `experiments/results/week4_pointnet_metrics.json`, `experiments/results/change_detection_week4_<tile>.csv` (calibrated rerun — overwrites the pre-calibration run), `experiments/results/change_detection_week4_metrics.json` (thresholds + calibration note added), `experiments/results/threshold_sweep_week4.csv`, `experiments/results/threshold_sweep_week4_pooled.csv`, `experiments/results/importance_map_week4_<tile>.csv`, `experiments/figures/confusion_matrix_week4_pointnet.png`, `experiments/figures/importance_map_week4_<tile>.png`
- `experiments/results/experiment_metrics.csv` — appended (stale pre-calibration Week 4 change-detection rows removed, keeping the calibrated rerun)
- `configs/preprocessing_config.yaml` — calibrated thresholds + rationale recorded in the config
- `scripts/run_change_detection.py` — detection thresholds now read from the config (was hardcoded defaults)
- `data/synthetic/synthetic_5135_54430_altered.npz`, `data/synthetic/synthetic_5135_54430_change_mask.npz` (new; 5080_54400 pair regenerated identically, seed 42)

## Bugs / notes (recorded, not hidden)

1. **Stale metrics rows (fixed):** the first Week 4 change-detection run (old thresholds) appended rows to `experiment_metrics.csv` before the calibrated rerun; the stale rows were removed, keeping the calibrated rerun (CSV went from 11 rows to 9). The JSON metrics file was overwritten by the calibrated rerun and its accuracy values were cross-checked against the CSVs (0.9868 / 0.9860) — correct.
2. **Week 4 val accuracy is not comparable to Week 3** (block-level vs tile-level holdout — see §Honesty notes). No code bug; a comparison trap, recorded here.

## Tests run

- Full suite `python -m pytest tests/ -q` — **31 passed, 0 failed in 149.13 s** (same 31 tests as Week 3; no test files were changed in Week 4).

## Unresolved problems / next steps (Week 5)

1. **PointNet++ upgrade decision** — Week 4 vegetation recall improved to 0.8196 with full-train data; boundary errors remain (Week 3 diagnosis) but no locality-gap measurement was made. Week 5: error analysis by original 15-class label + a scoped PointNet++ pilot decision.
2. **Precision 1.0 is a synthetic artefact** — the FP/recall trade-off cannot be measured until real temporal or noisy-registration data exist; do not present the detector as validated on real change.
3. **Importance thresholds are synthetic-calibrated** — re-validate on real temporal data before operational use.
4. **8iVFB still not downloaded** (VM network block, Week 2) — optional, does not block Weeks 5–7.
5. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
