# EcoHolo-6G — Week 5 Summary (Weeks 4–5 block, second half)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 5 — error analysis, PointNet++-lite pilot with matched-budget comparison, close-out of the Weeks 4–5 block
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §6.2, §9 Stage 3, §13. Followed; not changed.

## Completed tasks

1. **Error analysis of the Week 4 classifier** (`scripts/error_analysis_week5.py`, checkpoint `pointnet_week4.pt`): per-original-15-class error rates and per-height-above-ground-band miss / false-alarm rates on both test tiles.
2. **PointNet++-lite pilot** (`src/environmental_ai/pointnet_local.py`, `scripts/train_local_pointnet.py`): one kNN local-aggregation layer (k=16 neighbours, MLP on relative xyz + neighbour features, max-pooled) in front of the same PointNet backbone. Named honestly as a lite pilot — **not** full PointNet++ (no farthest-point sampling, no multi-scale grouping, no set-abstraction hierarchy).
3. **Matched-budget comparison** — the pilot was compared against a plain PointNet trained at the *same* budget (400 train blocks, 100 val blocks, 6 epochs, seed 42; `pointnet_matched_pilot.pt`), on both the val set and the test tiles, so the comparison is fair.
4. **Test-tile evaluation of the pilot** (`scripts/evaluate_local_pointnet.py`, experiment `week5_local_pilot`) with the same block protocol as `evaluate_model.py`.

## Actual outputs

### Error analysis — Week 4 classifier, test tiles (692,394 points)

Per original DALES 2 class (errors = points misclassified against the binary vegetation label):

| Class | n | Errors | Error rate |
|---|---|---|---|
| Ground | 330,169 | 770 | 0.0023 |
| Vegetation (class 1) | 31,886 | 15,454 | 0.4847 |
| Car | 5,423 | 2,669 | 0.4922 |
| Fence | 3,098 | 1,545 | 0.4987 |
| Tree (class 5) | 176,636 | 22,153 | 0.1254 |
| Pick-up | 1,308 | 868 | 0.6636 |
| Van & Truck | 627 | 384 | 0.6124 |
| Heavy-duty | 38 | 24 | 0.6316 |
| Utility pole | 4 | 2 | 0.5000 |
| Light pole | 5 | 0 | 0.0000 |
| Traffic pole | 5 | 5 | 1.0000 |
| Habitat (buildings) | 131,531 | 38,368 | 0.2917 |
| Complex | 8,417 | 649 | 0.0771 |
| Annex | 3,247 | 1,229 | 0.3785 |

Per height-above-ground band (pooled test tiles):

| HAG band | Veg n | Veg miss rate | Non-veg n | Non-veg false-alarm rate |
|---|---|---|---|---|
| 0–0.5 m | 5,489 | **0.9922** | 168,275 | 0.0008 |
| 0.5–1.0 m | 5,638 | 0.7568 | 8,057 | 0.1437 |
| 1.0–2.0 m | 15,071 | 0.3514 | 10,912 | 0.5679 |
| 2.0–5.0 m | 42,455 | 0.2793 | 44,408 | 0.4417 |
| 5.0–40.0 m | 138,663 | 0.0688 | 94,463 | 0.2054 |

**Reading.** The classifier is effectively a height classifier with a soft boundary near 1–2 m: low vegetation (< 0.5 m HAG) is missed 99.2% of the time, while vegetation above 5 m is detected 93.1% of the time. The two error modes are mirror images — low vegetation confused with ground, and elevated non-vegetation (Habitat 29.2% false alarm, Car 49.2%, Fence 49.9%, vehicles 61–66%) confused with vegetation. Small classes (poles, heavy-duty) have n ≤ 38, so their rates are noise, not findings. File: `experiments/results/error_analysis_week5.json`.

### PointNet++-lite pilot — matched-budget comparison (400 train / 100 val blocks, 6 epochs)

| Model | Best val acc | Test acc | Test macro F1 | Test veg F1 | Test veg recall | Per-epoch time |
|---|---|---|---|---|---|---|
| Plain PointNet (matched) | 0.9021 | **0.8733** | **0.8446** | **0.7777** | 0.7361 | ~40 s (batch 16) |
| Local PointNet (lite pilot) | 0.8922 | 0.8604 | 0.8356 | 0.7719 | 0.7845 | ~60 s (batch 8) |

Per test tile — pilot: 5080_54400 acc 0.8379 / macro F1 0.8082; 5135_54430 acc 0.8829 / macro F1 0.8629. Matched PointNet: 5080_54400 acc 0.8495 / macro F1 0.8141; 5135_54430 acc 0.8972 / macro F1 0.8747. The pilot loses on both tiles. Full per-tile numbers: `experiments/results/week5_pointnet_matched_metrics.json`, `week5_local_pilot_metrics.json`.

**Decision: the local pilot is NOT adopted, and full PointNet++ is not pursued in this project.** At matched budget the lite pilot is worse on every headline metric (test accuracy −1.29 pt, macro F1 −0.90 pt) and ~1.5× slower per epoch, with the single kNN layer not separating planar walls from foliage at 0.5 m voxels either. The one thing it did improve — vegetation recall 0.7361 → 0.7845 at matched budget — came with a precision drop (0.8244 → 0.7597), i.e. it predicts vegetation more often, not more accurately. The Week 4 full-budget PointNet (800 blocks, 12 epochs; test acc 0.8785, macro F1 0.8574, veg recall 0.8196) remains the project classifier for Weeks 6–16. This is a negative result, recorded as such — the Weeks 4–5 block's classification work is closed with the PointNet, not with PointNet++.

**Caveat on the val comparison:** the two pilots' val block sets were drawn with different seeds (local pilot val seed 43, matched PointNet val seed 42 default), so the val numbers are approximately, not exactly, comparable. The test-tile numbers (same test set, same protocol) are the binding comparison, and they agree with the val direction.

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Error analysis 23.4 s; local pilot training 363.2 s (6 epochs, ~60 s/epoch); matched PointNet training 240.8 s (6 epochs, ~40 s/epoch); local test evaluation 59.3 s; matched PointNet test evaluation 23.5 s.

## Files created / changed

- `scripts/error_analysis_week5.py`, `experiments/results/error_analysis_week5.json`
- `src/environmental_ai/pointnet_local.py`, `scripts/train_local_pointnet.py`, `scripts/evaluate_local_pointnet.py`
- `experiments/checkpoints/pointnet_local_pilot.pt`, `experiments/checkpoints/pointnet_matched_pilot.pt`, `experiments/logs/train_local_pilot.json`
- `experiments/results/week5_local_pilot_metrics.json`, `experiments/results/week5_pointnet_matched_metrics.json`
- `experiments/results/experiment_metrics.csv` — appended (2 experiments + per-tile rows)

## Bugs found and fixed (recorded, not hidden)

1. **Error-analysis HAG column:** first version read `features[:, 4]`; the processed feature array has 4 columns `[intensity, HAG_m, density, z_std]`, so HAG is column 1, not column 4. Fixed before any numbers were reported.
2. **Local evaluation script, two bugs:** (a) `torch.tensor(x).transpose(1, 2)` on a 2-D block tensor — missing batch dimension; fixed to `unsqueeze(0).transpose(1, 2)`. (b) `out.argmax(1).numpy()` is shape (1, 1024) — fixed to `[0]`. Both fixed; the reported numbers are from the fixed script.

## Unresolved problems / next steps (Week 6)

1. **Classifier closed for this project** (PointNet, Week 4). The residual error is structural (height-boundary confusion at 0.5 m voxels); no further classifier work is planned — Weeks 6–7 use the Week 4 classifier's importance maps.
2. **Precision 1.0 on change detection is a synthetic artefact** (Week 4) — unchanged; FP/recall trade-off unmeasurable until real temporal or noisy-registration data exist.
3. **8iVFB still not downloaded** (VM network block, Week 2) — optional, does not block Weeks 6–7.
4. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
