# EcoHolo-6G — Week 8 Summary (channel simulation)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 8 — AWGN and Rayleigh channel simulation, SNR sweeps, link bitrate/throughput/latency
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §6.5, §9 Stage 5, §13. Followed; not changed.

## Completed tasks

1. **Channels implemented** (`src/semantic_comm/channel.py`): AWGN (y = z + n) and Rayleigh fading (magnitude-only fading per symbol, no CSI/equalisation at the receiver — a stated non-goal), σ² = 10^(−SNR/10), applied to the power-normalised DeepJSCC symbols.
2. **SNR sweep** (`scripts/evaluate_deepjscc.py --mode stratified`): SNR ∈ {−5, 0, 5, 10, 15, 20} dB × {AWGN, Rayleigh}, 60 blocks per run (20 per importance level; 10 dB runs use 120 blocks, 40 per level), held-out test tiles. Semantic models per level vs the non-semantic medium model on the same blocks.
3. **Quality lookup built** (`experiments/results/deepjscc_snr_sweep.csv`, stratified rows only — 36 level rows + 12 pooled rows): the table the Week 9 MAPPO environment reads. The env refuses to run without it — no assumed quality curve.
4. **Link numbers** (same module): symbols/block, 16-QAM-equivalent bits, Shannon spectral efficiency capped at 4 bits/s/Hz, transmission time and throughput at 10 MHz.
5. **Encode/decode timing measured** (Week 7, used here): medium encode 1.76 ms/block, decode 1.40 ms/block (CPU VM, batch-8 amortised).
6. **Figure:** D1 PSNR vs SNR per fidelity, both channels (`experiments/figures/deepjscc_d1_vs_snr.png`).

## Actual outputs

### D1 PSNR (dB) vs SNR — semantic, stratified, test tiles

| Channel | Level | −5 dB | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB |
|---|---|---|---|---|---|---|---|
| AWGN | high | 25.51 | 27.82 | 30.23 | 32.37 | 34.27 | 35.19 |
| AWGN | medium | 24.56 | 27.19 | 29.36 | 31.05 | 33.04 | 33.98 |
| AWGN | low | 24.30 | 26.79 | 29.05 | 30.77 | 32.90 | 34.01 |
| Rayleigh | high | 25.18 | 27.02 | 28.69 | 29.42 | 30.18 | 30.42 |
| Rayleigh | medium | 24.52 | 26.42 | 28.03 | 28.82 | 29.70 | 29.98 |
| Rayleigh | low | 24.05 | 26.10 | 27.72 | 28.63 | 29.44 | 29.79 |

### D1 PSNR (dB) vs SNR — non-semantic medium model, same blocks

| Channel | Level | −5 dB | 0 dB | 5 dB | 10 dB | 15 dB | 20 dB |
|---|---|---|---|---|---|---|---|
| AWGN | high blocks | 24.65 | 26.84 | 28.95 | 30.65 | 32.34 | 33.24 |
| AWGN | medium blocks | 24.72 | 27.13 | 29.34 | 31.06 | 33.09 | 34.02 |
| AWGN | low blocks | 25.33 | 27.67 | 29.92 | 31.78 | 33.75 | 34.68 |
| Rayleigh | high blocks | 24.22 | 26.08 | 27.60 | 28.39 | 29.08 | 29.30 |
| Rayleigh | medium blocks | 24.59 | 26.44 | 28.19 | 28.81 | 29.85 | 29.92 |
| Rayleigh | low blocks | 24.81 | 26.86 | 28.58 | 29.31 | 30.18 | 30.38 |

### Chamfer distance — semantic (for the record; full table in `deepjscc_snr_sweep.csv`)

AWGN high: 0.02432 (−5 dB) → 0.00261 (20 dB); AWGN low: 0.04174 → 0.00449. Rayleigh high: 0.02636 → 0.00810; Rayleigh low: 0.04429 → 0.01223. D2 PSNR tracks D1 with a +5–7 dB offset (e.g. AWGN high 31.54 dB at −5 dB → 40.44 dB at 20 dB); D2 uses PCA normals estimated on the true cloud — a stated approximation, not MPEG reference software.

### Reading

- **Quality rises ~10 dB D1 from −5 to 20 dB SNR (AWGN)** and saturates above ~15 dB (15→20 dB gains only +0.9–1.1 dB) — the encoder/decoder, not the channel, becomes the bottleneck.
- **Rayleigh saturates hard:** above 10 dB the high-fidelity curve flattens (29.42 → 30.42 dB from 10 to 20 dB) — deep fades dominate the error, and with no equalisation extra SNR does not help. Rayleigh costs 2–5 dB vs AWGN at the same SNR, worst at high SNR.
- **The semantic high-fidelity advantage grows with SNR:** +0.86 dB at −5 dB → +1.72 dB at 10 dB → +1.95 dB at 20 dB (AWGN, vs the baseline on high blocks). At −5 dB the channel noise swamps the fidelity difference; the importance mechanism matters most at moderate-to-good SNR.
- **Low-fidelity semantic is consistently ~1 dB below the baseline** at every SNR (e.g. AWGN 10 dB: 30.77 vs 31.78 dB) — the price of halving the symbols, paid on low-importance blocks by design.

### Link numbers — per 256-point block at 10 MHz (model, not measured radio)

| SNR | Fidelity | Symbols/block | Equiv. bits/block | Spectral eff. (bits/s/Hz) | Tx time | Throughput |
|---|---|---|---|---|---|---|
| 0 dB | low / medium / high | 4,096 / 8,192 / 16,384 | 16,384 / 32,768 / 65,536 | 1.00 | 1.64 / 3.28 / 6.55 ms | 10.00 Mbps |
| 10 dB | low / medium / high | 4,096 / 8,192 / 16,384 | 16,384 / 32,768 / 65,536 | 3.46 | 0.47 / 0.95 / 1.89 ms | 34.59 Mbps |
| 20 dB | low / medium / high | 4,096 / 8,192 / 16,384 | 16,384 / 32,768 / 65,536 | 4.00 (capped) | 0.41 / 0.82 / 1.64 ms | 40.00 Mbps |

"Equivalent bits" assumes 4 bits/symbol (16-QAM-equivalent) for a digital reference — DeepJSCC symbols are analogue, so these are equivalent-digital numbers, labelled as such. Transmission time is per block at the full 10 MHz; with 3 devices sharing the band, per-device times are ~3× longer at equal shares (the Week 9–10 environment models this). End-to-end per-block latency at 10 dB, medium fidelity, full bandwidth: encode 1.76 ms + tx 0.95 ms + decode 1.40 ms ≈ 4.1 ms + queueing — well inside the 100 ms model deadline (Week 9 environment).

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Sweep: 10 runs × 60 blocks ≈ 6 s each + 2 × 120-block 10 dB runs ≈ 12 s each ≈ 85 s total. Figure ~6 s.

## Files created / changed

- `src/semantic_comm/channel.py` (AWGN/Rayleigh/link numbers — written Week 6, exercised here)
- `experiments/results/deepjscc_snr_sweep.csv` (quality lookup, stratified only)
- `experiments/results/deepjscc_metrics.csv` (sweep rows appended; 100 rows after the Week 7 dedup)
- `experiments/figures/deepjscc_d1_vs_snr.png`
- `configs/energy_config.yaml` (energy/latency model constants + reward coefficients, for Weeks 9–11)

## Unresolved problems / next steps (Weeks 9–10)

1. MAPPO environment (`src/rl/env.py`, drafted) reads the Week 8 lookup — verify it loads and the quality function returns the swept values.
2. No equalisation / CSI feedback — Rayleigh saturation above 10 dB is a known limitation of the no-CSI baseline.
3. No ns-3/5G-LENA validation (report §11, §19.7) — Python channel simulation only, as scoped for this VM.
4. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
