# EcoHolo-6G — Week 12 Summary (multi-user evaluation and baseline comparison)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 12 — multi-user experiments (1 gNB, 3 devices) and comparison against all 7 baselines
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §9 Stage 8, §12, §13. Followed; not changed.

## Completed tasks

1. **Rayleigh-channel training:** MAPPO, IPPO and Single-Agent PPO each retrained 300 episodes on Rayleigh (seed 42); training rewards last 50: MAPPO 8.08, IPPO 6.85, SINGLE 7.85.
2. **Non-semantic quality lookup** (`experiments/results/deepjscc_snr_sweep_nonsemantic.csv`, 48 rows, stratified only) and env support (`quality_variant="nonsemantic"`, `src/rl/env.py`).
3. **Full comparison** (`scripts/evaluate_rl.py`, paired: fresh env per policy, same seed 123, 50 episodes × 20 steps) on AWGN and Rayleigh, semantic and non-semantic quality.
4. **Conventional-compression proxy built and REJECTED** (`scripts/gpcc_proxy.py`, `experiments/results/gpcc_proxy.json`) — see §G-PCC/V-PCC.

## Actual outputs — full baseline comparison (paired, 50 episodes, seed 123)

### AWGN

| # | Baseline (report §12) | Reward/ep | Mean D1 | Energy/frame | Mean latency | Deadline viol. | Jain fairness |
|---|---|---|---|---|---|---|---|
| 7 | **Proposed MAPPO (semantic)** | **7.97** | 31.19 dB | 3.718 J | 66.0 ms | 0.164 | 0.9952 |
| 3 | Non-semantic DeepJSCC + Round Robin | −0.98 | 29.82 dB | 3.973 J | 124.5 ms | 0.347 | 0.9923 |
| 4 | Round Robin (semantic, medium) | −0.99 | 29.79 dB | 3.973 J | 124.5 ms | 0.347 | 0.9921 |
| 5 | Single-Agent PPO (semantic) | 8.34 | 31.19 dB | 3.719 J | 89.8 ms | 0.191 | 0.9917 |
| 6 | Independent PPO (semantic) | 8.34 | 31.19 dB | 3.730 J | 73.5 ms | 0.108 | 0.9952 |
| — | ALWAYS_LOW (context) | 5.77 | 29.56 dB | 3.709 J | 79.7 ms | 0.164 | 0.9916 |
| — | ALWAYS_HIGH (context) | −17.47 | 30.81 dB | 4.352 J | 210.9 ms | 1.000 | 0.9919 |
| 1 | G-PCC + LDPC | **not measured** (see §G-PCC/V-PCC) | — | — | — | — | — |
| 2 | V-PCC + LDPC | **not measured** (see §G-PCC/V-PCC) | — | — | — | — | — |

### Rayleigh

| # | Baseline | Reward/ep | Mean D1 | Energy/frame | Mean latency | Deadline viol. | Jain fairness |
|---|---|---|---|---|---|---|---|
| 7 | **Proposed MAPPO (semantic)** | **8.08** | 28.55 dB | 3.725 J | 70.5 ms | 0.070 | 0.9986 |
| 3 | Non-semantic DeepJSCC + Round Robin | −1.89 | 27.93 dB | 3.973 J | 124.5 ms | 0.347 | 0.9969 |
| 4 | Round Robin (semantic, medium) | −1.92 | 27.87 dB | 3.973 J | 124.5 ms | 0.347 | 0.9969 |
| 5 | Single-Agent PPO (semantic) | 7.77 | 28.55 dB | 3.727 J | 71.5 ms | 0.081 | 0.9986 |
| 6 | Independent PPO (semantic) | 7.04 | 28.55 dB | 3.729 J | 73.5 ms | 0.108 | 0.9986 |
| — | ALWAYS_LOW (context) | 4.81 | 27.58 dB | 3.709 J | 79.7 ms | 0.164 | 0.9965 |
| — | ALWAYS_HIGH (context) | −18.62 | 28.45 dB | 4.352 J | 210.9 ms | 1.000 | 0.9972 |

**Reading (honest).** The proposed MAPPO beats Round Robin by +8.96 (AWGN) / +10.00 (Rayleigh) reward/episode and beats the non-semantic DeepJSCC + Round Robin baseline by +8.95 / +9.97 — but almost all of that gap is the *scheduler* (learned gNB allocation + max power + low fidelity), not the semantic codec: the non-semantic and semantic Round Robin rows are nearly identical (−0.98 vs −0.99 AWGN; −1.89 vs −1.92 Rayleigh), because at fixed medium fidelity the two codecs measure the same (31.05 vs 31.06 dB D1 at 10 dB AWGN, Week 7). The semantic advantage in this environment is the *fidelity adaptation* the importance map enables — and the learned policies do not adapt fidelity (100% low at every SNR, Weeks 9–10), so the measured MAPPO-vs-baseline gap cannot be credited to semantic communication; it is a resource-allocation gap. The paper must say this.
**MAPPO vs the other RL baselines is channel-dependent:** on AWGN, IPPO/SINGLE (8.34) beat MAPPO (7.97); on Rayleigh, MAPPO (8.08) beats SINGLE (7.77) and IPPO (7.04). The CTDE advantage appears only under fading, where coordination matters more. No blanket "MAPPO is best" claim is supported.
**Energy/frame barely differs** across policies (3.71–3.97 J) — the fixed sensing/processing terms dominate (Week 11). Latency and violations are where the policies separate: MAPPO 66.0/70.5 ms vs Round Robin 124.5 ms on both channels; violations 0.070–0.164 (learned) vs 0.347 (RR) vs 1.000 (ALWAYS_HIGH).
**Rayleigh costs ~2.6 dB D1** vs AWGN for MAPPO (28.55 vs 31.19 dB) at similar energy — the no-CSI fading penalty (Week 8).

## G-PCC / V-PCC — not measured (honest gap)

A voxel-quantisation proxy was built (`scripts/gpcc_proxy.py`): quantise each 256-point block to 8/10/12 bits per axis, reconstruct at voxel centres, measure Chamfer/D1/D2 with the same metric code. It returned D1 **56 dB (8-bit), 68 dB (10-bit), 80 dB (12-bit)** — and was **rejected as non-comparable**: on per-block normalised coordinates, 256 points in a 1024³ grid almost never share a voxel, so the proxy measures sub-voxel rounding, not codec performance; and its bit accounting (30 raw bits/point + LDPC 1.25×) cannot be compared with DeepJSCC's 4-bit-equivalent symbols. Real G-PCC needs the MPEG reference encoder (octree occupancy coding on original-scale coordinates) and V-PCC needs a projection + HEVC pipeline; neither is available on this VM. **Baselines 1 and 2 are therefore marked not measured in the table above and in the paper's limitations** — no fabricated numbers are reported for them. The DeepJSCC-vs-non-semantic-DeepJSCC comparison (baseline 3) is the measured neural-codec comparison.

## Consistency note

The nonsemantic eval files (`rl_eval_awgn_nonsemantic.json`, `rl_eval_rayleigh_nonsemantic.json`) also contain learned-policy rows: those are the *semantic-trained* policies evaluated under nonsemantic quality (policy transfer, not retrained). Only the ROUND_ROBIN row from those files is used as baseline 3. The ALWAYS_LOW/HIGH rows under nonsemantic quality are meaningless (a non-semantic system has no fidelity choice) and are not used.

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Rayleigh training: MAPPO 95.2 s, IPPO 93.6 s, SINGLE 98.3 s (300 episodes each). Evaluations: ~30–40 s per 50-episode run (6 policies). G-PCC proxy: 9.4 s (60 blocks × 3 bit-depths).

## Files created / changed

- `experiments/checkpoints/rl_{mappo,ippo,single}_rayleigh.pt`, `experiments/logs/train_rl_{mappo,ippo,single}_rayleigh.json`
- `experiments/results/rl_eval_rayleigh.json`, `rl_eval_awgn_nonsemantic.json`, `rl_eval_rayleigh_nonsemantic.json`
- `experiments/results/deepjscc_snr_sweep_nonsemantic.csv`
- `scripts/gpcc_proxy.py`, `experiments/results/gpcc_proxy.json` (rejected proxy — kept for the record, not used in the table)
- `src/rl/env.py` — `quality_variant` support; `scripts/evaluate_rl.py` — `--quality-variant`

## Unresolved problems / next steps (Weeks 13–14)

1. G-PCC/V-PCC remain unmeasured (no reference encoders on this VM) — paper limitation.
2. Ablations (10) + contribution validation against the evidence.
3. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.
