# EcoHolo-6G — Week 7 Summary (Weeks 6–7 block, second half)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 7 — DeepJSCC retrained on local blocks + completed evaluation vs the non-semantic baseline
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §6.3, §9 Stage 4, §13. Followed; not changed.

## Completed tasks

1. **Retrained all 4 DeepJSCC models on spatially local blocks** (`scripts/train_deepjscc.py --block-mode local`, the Week 6 fix): each 256-point block is the 256 nearest neighbours of a random seed point in a train tile — the deployment unit. Same budget as Week 6 (12 epochs, 1,000 train + 100 val blocks, batch 8, seed 42). Checkpoints overwritten with `block_mode: local` recorded.
2. **Stratified evaluation** (`scripts/evaluate_deepjscc.py --mode stratified`): 120 held-out blocks from the two test tiles, 40 centred on high-importance cells, 40 on medium, 40 on low, at 10 dB AWGN and 10 dB Rayleigh. Semantic model of the block's level vs the non-semantic medium model on the same blocks.
3. **Encode/decode timing measured** (CPU VM, batch-8 amortised, 256-point blocks): medium encode 1.76 ms/block, decode 1.40 ms/block → `experiments/results/deepjscc_timing.json` (used by the Week 9–11 energy model).

## Actual outputs

### Training (local blocks) — best val Chamfer, AWGN 10 dB val

| Model | Best val Chamfer |
|---|---|
| Semantic high (64 sym/pt) | 0.00468 |
| Semantic medium (32 sym/pt) | 0.00673 |
| Semantic low (16 sym/pt) | 0.00822 |
| Non-semantic medium (32 sym/pt) | 0.00659 |

Fidelity ordering is now clean (high < medium < low), unlike the scattered run where low ≈ medium. Local blocks are harder than scattered ones (high 0.00468 vs 0.00391 scattered).

### Evaluation — stratified, 10 dB, test tiles (40 blocks per level)

**AWGN 10 dB:**

| Block level | Semantic (its fidelity) | Non-semantic medium (same blocks) |
|---|---|---|
| High | Chamfer 0.00523, **D1 32.37 dB**, D2 37.69 dB | Chamfer 0.00785, D1 30.65 dB, D2 35.93 dB |
| Medium | Chamfer 0.00693, D1 31.05 dB, D2 36.46 dB | Chamfer 0.00691, D1 31.06 dB, D2 36.70 dB |
| Low | Chamfer 0.00884, D1 30.77 dB, D2 36.80 dB | Chamfer 0.00702, D1 31.78 dB, D2 37.86 dB |
| **Pooled (equal levels)** | Chamfer 0.00700, D1 31.39 dB, D2 36.98 dB | Chamfer 0.00726, D1 31.17 dB, D2 36.83 dB |

**Rayleigh 10 dB:**

| Block level | Semantic | Non-semantic medium |
|---|---|---|
| High | Chamfer 0.01066, **D1 29.42 dB**, D2 34.57 dB | Chamfer 0.01337, D1 28.39 dB, D2 33.61 dB |
| Medium | Chamfer 0.01186, D1 28.82 dB, D2 34.40 dB | Chamfer 0.01187, D1 28.81 dB, D2 34.41 dB |
| Low | Chamfer 0.01479, D1 28.63 dB, D2 34.86 dB | Chamfer 0.01271, D1 29.31 dB, D2 35.34 dB |
| **Pooled (equal levels)** | Chamfer 0.01243, D1 28.96 dB, D2 34.61 dB | Chamfer 0.01265, D1 28.84 dB, D2 34.45 dB |

**Reading (honest).** The semantic system wins where it spends symbols and loses where it saves them — exactly as designed, not a free lunch:
- **High-importance blocks: +1.72 dB (AWGN) / +1.03 dB (Rayleigh) D1** over the baseline, at 2× the symbols (16,384 vs 8,192 per block).
- **Medium blocks: tied** (±0.01 dB) at the same symbols — the importance-weighted loss gives no measurable gain at equal fidelity.
- **Low-importance blocks: −1.01 dB (AWGN) / −0.68 dB (Rayleigh) D1**, at half the symbols (4,096 vs 8,192).
- **Deployment-weighted pooled** (levels weighted by the measured Week 4 cell distribution — low 97.5%, medium 2.1%, high 0.4% — not by the equal 40/40/40 eval mix): AWGN D1 **30.78 dB (semantic) vs 31.76 dB (baseline)**, Rayleigh **28.64 vs 29.30 dB**, at **4,229 vs 8,192 symbols/block (−48.4%)**. So the system trades ~1 dB of average D1 for roughly half the symbols; the quality gain is concentrated on the few high-importance blocks. The equal-mix pooled numbers (+0.22 dB AWGN) must **not** be quoted as deployment performance — they overweight high/medium blocks 250×/12× relative to reality.

**Rayleigh costs ~2.5 dB D1 vs AWGN at 10 dB** for both variants (pooled 28.96 vs 31.39 dB semantic) — no equalisation is used (stated non-goal), so this is the no-CSI baseline cost of fading.

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Local-block retraining ~681 s (4 models × 12 epochs, ~11–17 s/epoch); stratified eval ~12 s per 120-block run; timing measurement ~5 s.

## Files created / changed

- `scripts/train_deepjscc.py` — `--block-mode local|random` (default local), block_mode recorded in checkpoints/logs
- `scripts/evaluate_deepjscc.py` — `--mode stratified|random` (default stratified); per-level + pooled summaries; symbols/block recorded
- `experiments/checkpoints/deepjscc_{semantic_high,semantic_medium,semantic_low,nonsemantic_medium}.pt` (local-block retrain)
- `experiments/logs/train_deepjscc_*.json` (local retrain)
- `experiments/results/deepjscc_eval_stratified_{awgn,rayleigh}_10db.json`, `experiments/results/deepjscc_metrics.csv` (see §Bugs/notes for the dedup), `experiments/results/deepjscc_timing.json`
- `tests/test_semantic.py` — 8 passed (see Week 6)

## Bugs / notes (recorded, not hidden)

1. **Duplicate 10 dB rows in `deepjscc_metrics.csv`:** the stratified AWGN 10 dB eval ran twice (scattered models, then local models) under the same experiment name; the CSV was deduplicated keeping the last occurrence (local models) per (experiment, variant, level): 108 → 100 rows. The scattered-run stratified numbers survive only in the Week 6 summary text.
2. **Random-mode 10 dB rows vs stratified rows:** the random-block eval (Week 6) and stratified eval share SNR/channel/level keys; the Week 8 lookup CSV is built from stratified rows only, so the two distributions never mix there.
3. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.

## Unresolved problems / next steps (Week 8)

1. SNR sweep across −5…20 dB for both channels (Week 8) — the quality lookup the MAPPO environment needs.
2. Link bitrate/throughput/latency numbers per SNR and fidelity.
3. D2 PSNR uses PCA normals estimated on the true cloud (eval only) — a stated approximation, not MPEG reference software.
