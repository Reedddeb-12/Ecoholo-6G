# EcoHolo-6G — Week 6 Summary (Weeks 6–7 block, first half)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 6 — DeepJSCC design + first training run
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §6.3, §9 Stage 4, §13. Followed; not changed.

## Completed tasks

1. **Design** (`src/semantic_comm/deepjscc.py`): importance-aware DeepJSCC encoder-decoder in PyTorch. A 256-point block (7 channels/point — block-normalised xyz + intensity, height above ground / 30, log1p density, log1p z-std, the same 7 channels as the classifier) is encoded per point to a latent vector, power-normalised per block to unit average symbol power, passed through the channel, and decoded per point back to xyz. Three fidelity levels, driven by the Week 4 importance map: high 64, medium 32, low 16 symbols/point. Loss: symmetric Chamfer distance on reconstructed xyz.
2. **Semantic vs non-semantic variants:** the semantic variant weights the loss per point by its cell importance (high 3.0, medium 2.0, low 1.0) and encodes each block at its majority level's fidelity; the non-semantic baseline is the identical architecture and training budget with uniform loss weights and fixed medium fidelity. Both train over the same SNR distribution ({0, 5, 10, 15, 20} dB, AWGN/Rayleigh alternating per epoch), so the only difference is importance awareness.
3. **Train-tile importance maps** (`scripts/build_train_importance.py`): the Week 4 importance maps existed only for the test tiles, but DeepJSCC must train on train tiles — so the exact Week 4 protocol (same synthetic patches, 60% removal, seed 42, calibrated thresholds) was applied to all 4 train tiles using the Week 4 classifier checkpoint. Train-tile counts: high 65, medium 205, low 9,795 cells. These train-tile change results are **not** evaluation results — they exist only to weight DeepJSCC training.
4. **Channel module** (`src/semantic_comm/channel.py`, Week 8 work pulled forward because training needs it): AWGN (y = z + n) and Rayleigh (magnitude-only fading per symbol, no CSI/equalisation at the receiver — a stated non-goal for Week 8) with σ² = 10^(−SNR/10); link-budget helpers (symbols/block, 16-QAM-equivalent bits, Shannon spectral efficiency capped at 4 bits/s/Hz, tx time, throughput).
5. **First training run** (`scripts/train_deepjscc.py`): all 4 models (semantic high/medium/low + non-semantic medium), 12 epochs, 1,000 train blocks + 100 val blocks of 256 points from the 4 train tiles, batch 8, Adam lr 0.001, seed 42. First run used **uniform-random scattered blocks**.
6. **First evaluation** (`scripts/evaluate_deepjscc.py`): held-out blocks from the two test tiles (never used in DeepJSCC training), Chamfer / D1 PSNR / D2 PSNR per block (D2 with normals by local PCA, k=8; peak = bounding-box diagonal of the true block).
7. **Tests:** 8 new tests (`tests/test_semantic.py`) — fidelity dims, encoder power normalisation, shapes, Chamfer identity, AWGN noise scaling, Rayleigh shape, link-number scaling — **8 passed**. (One test initially asserted exact 0.0 Chamfer for identical clouds; cdist gives ~2e-7 in float32, so the assertion was relaxed to < 1e-6 — a test fix, not a code fix.)

## Actual outputs — first training run (scattered blocks)

Best val Chamfer (AWGN 10 dB val): semantic high **0.00391**, semantic medium 0.00666, semantic low 0.00677, non-semantic medium 0.00662. Training ~11–17 s/epoch; all 4 models in ~683 s total. Checkpoints: `experiments/checkpoints/deepjscc_{semantic_high,semantic_medium,semantic_low,nonsemantic_medium}.pt` (later overwritten by the Week 7 local-block retrain — see below).

First evaluation at 10 dB AWGN, 120 uniform-random test blocks: semantic (low, since every random block is majority-low) Chamfer 0.00688, D1 30.83 dB, D2 39.92 dB vs non-semantic medium Chamfer 0.00683, D1 30.86 dB, D2 39.87 dB — essentially tied, at half the symbols (4,096 vs 8,192 per block).

## The finding that changed the plan (Week 7 work)

Stratified evaluation — blocks centred on a cell of each importance level, so every fidelity is actually exercised — exposed a distribution shift: the scattered-block-trained models scored Chamfer **0.14–0.25** (D1 15–20 dB) on spatially local blocks at 10 dB AWGN, vs 0.0068 on scattered blocks. The model had learned the marginal distribution of scattered points, not local-region geometry — and local blocks are the deployment unit (a spatial region is what gets transmitted). The Week 6 models are therefore **not** the evaluated system; Week 7 retrained on spatially local blocks (256 nearest neighbours of a random seed point) and re-evaluated. The scattered-run numbers above are kept here as the first run, labelled as such, and the scattered checkpoints were overwritten by the local-block retrain.

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Train-tile importance maps 59.6 s total (4 tiles); first DeepJSCC training ~683 s (4 models × 12 epochs); random-block eval 10.8 s (120 blocks); stratified eval ~12 s (120 blocks).

## Files created / changed

- `src/semantic_comm/{__init__,deepjscc,channel}.py`
- `scripts/{build_train_importance,train_deepjscc,evaluate_deepjscc}.py`
- `experiments/results/importance_map_train_<tile>.csv` (4), `change_detection_train_<tile>.csv` (4), `data/synthetic/synthetic_<train-tile>_*` (8 files)
- `experiments/logs/train_deepjscc_{semantic_high,semantic_medium,semantic_low,nonsemantic_medium}.json` (first run; overwritten by Week 7 retrain logs with `block_mode: local`)
- `experiments/results/deepjscc_eval_random_awgn_10db.json`, `experiments/results/deepjscc_metrics.csv` (first rows)
- `tests/test_semantic.py` (8 tests)

## Unresolved problems / next steps (Week 7)

1. **Distribution shift (found this week, fixed in Week 7):** scattered-block training does not generalise to local blocks; retrain on local blocks and re-evaluate stratified.
2. **Per-level evaluation needs stratified sampling** — random blocks are almost always majority-low (high cells are 19/5,031), so random evaluation cannot exercise high/medium fidelity at all.
3. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
