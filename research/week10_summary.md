# EcoHolo-6G — Week 10 Summary (Weeks 9–10 block, second half)

**Project:** EcoHolo-6G: Multi-Agent Semantic Communication for Energy-Efficient 3D Environmental Monitoring in 6G Wireless Networks
**Week:** 10 — MAPPO completed evaluation (after the transmit-power model fix)
**Date completed:** 10 December 2026
**Audience:** prepared for presentation to Dr. Saeed Hamood Alsamhi, University of Galway, as the internship/onboarding project. No message was sent to Dr. Alsamhi; these are drafts only, for the user to send or approve first.
**Canonical reference used:** `EcoHolo-6G_Project_Report.md` §6.4, §9 Stage 6, §11, §8. Followed; not changed.

## Completed tasks

1. **Model fix (the Week 9 finding):** transmit power now feeds back into the link — effective SNR = drawn SNR + 10·log10(P_tx/0.25), used for both the quality lookup and the spectral efficiency (`src/rl/env.py`). A test asserts the fix (`test_transmit_power_improves_effective_snr`).
2. **Retrained all three modes** (300 episodes each, AWGN, seed 42) after the fix. (Note: a runtime restart interrupted the retrain batch after MAPPO and IPPO; SINGLE was verified incomplete from its checkpoint timestamp and retrained separately — all three retrained checkpoints and logs are verified on disk.)
3. **Completed evaluation** (`scripts/evaluate_rl.py`, paired: fresh env per policy, same seed 123, 50 episodes).

## Actual outputs — completed evaluation (AWGN, 50 episodes, seed 123, paired)

| Policy | Reward/ep | Mean D1 | Energy/ep | Energy/frame | Mean latency | Deadline viol. | Jain fairness |
|---|---|---|---|---|---|---|---|
| **MAPPO** | 7.97 | 31.19 dB | 74.37 J | 3.718 J | 66.0 ms | 0.164 | 0.9952 |
| **IPPO** | 8.34 | 31.19 dB | 74.59 J | 3.730 J | 73.5 ms | 0.108 | 0.9952 |
| **SINGLE** | 8.34 | 31.19 dB | 74.59 J | 3.730 J | 73.5 ms | 0.108 | 0.9952 |
| ALWAYS_LOW | 5.77 | 29.56 dB | 74.18 J | 3.709 J | 79.7 ms | 0.164 | 0.9916 |
| ROUND_ROBIN (medium) | −0.99 | 29.79 dB | 79.46 J | 3.973 J | 124.5 ms | 0.347 | 0.9921 |
| ALWAYS_HIGH | −17.47 | 30.81 dB | 87.04 J | 4.352 J | 210.9 ms | 1.000 | 0.9919 |

Training rewards (last 50 of 300 episodes): MAPPO 8.03, IPPO 8.39, SINGLE 8.39 (up from 4.93/2.97/4.92 before the fix — the power feedback is worth ~+3.1–5.4 reward/episode, because max power (+3 dB effective SNR) raises quality by ~+1.6 dB D1 and shortens transmission).

**Reading (honest).** After the fix the learned policies DO beat the fixed baselines: MAPPO +2.20 over ALWAYS_LOW, +8.96 over Round Robin; IPPO/SINGLE +2.57 over ALWAYS_LOW. But **MAPPO does not beat IPPO or SINGLE** (7.97 vs 8.34 for both) — the CTDE centralised critic gives no advantage here, and IPPO and SINGLE converged to *identical* deterministic policies, so their equal scores are verified, not a bug (see §Action analysis). The win over ALWAYS_LOW comes almost entirely from the gNB agent (max power + asymmetric bandwidth), not from fidelity adaptation — see below.

### Action analysis (all three learned policies, 50 eval episodes, 3,000 device-steps)

- **Fidelity: 100% low at every SNR (−5 to 20 dB) for all three policies.** Still no SNR-adaptive switching, even after the fix. At SNR 20 dB + max power, high fidelity would gain +1.18 dB D1 at no deadline cost (72 ms < 100 ms) — the policies do not take it. Diagnosis: the fidelity advantage (~+0.03 reward/step) is swamped by the step-to-step reward variance from SNR draws (~±0.5/step), so 300 episodes do not resolve the conditional switch. Longer training, lower-variance SNR, or reward shaping would be needed; recorded as future work, not claimed as solved.
- **gNB agent:** MAPPO always equal split + max power (0.5 W); IPPO and SINGLE always split (0.6, 0.2, 0.2) + max power. The asymmetric split wins on the violation *fraction*: at bad SNR, equal split violates on all three devices (fraction 1.0) while the asymmetric split lets device 1 through (fraction 0.67) — hence IPPO/SINGLE's lower violation rate (0.108 vs 0.164) despite higher mean latency (73.5 vs 66.0 ms). This is a property of the fractional violation metric, stated plainly.
- **Why max power is (near-)optimal here:** +3 dB effective SNR raises D1 ~+1.6 dB and shortens t_tx, while the energy cost is ~0.03–0.10 J/frame against a ~3.7 J/frame total — the power cost is ~1–3% of the frame energy, so the trade-off is lopsided. A tighter energy budget would change this (Week 11, ablation 10).

## Measured runtimes (CPU-only VM, 4 cores, ~8 GB RAM)

Retraining: MAPPO 99.7 s, IPPO 118.2 s, SINGLE 127.9 s (300 episodes each, 0.33–0.43 s/ep). Evaluation ~40 s (6 policies × 50 episodes).

## Files created / changed

- `src/rl/env.py` — power→SNR feedback (+ docstring note); `tests/test_rl.py` — power-feedback test added (8 RL tests now)
- `experiments/checkpoints/rl_{mappo,ippo,single}_awgn.pt` (retrained post-fix), `experiments/logs/train_rl_{mappo,ippo,single}_awgn.json`
- `experiments/results/rl_eval_awgn.json` (post-fix, paired)

## Bugs / notes (recorded, not hidden)

1. **Runtime restart during the retrain batch:** SINGLE's retrain did not finish before the restart (checkpoint timestamp 00:43:58 was the pre-fix run); it was retrained separately afterwards and verified (127.9 s, last-50 reward 8.385). MAPPO/IPPO retrains were verified complete from their logs/checkpoints before re-running anything.
2. **IPPO == SINGLE on every metric is verified, not a copy error:** both converged to the identical deterministic policy (always low, split (0.6, 0.2, 0.2), max power), so identical trajectories on the paired eval follow.
3. No meeting with Dr. Alsamhi is confirmed. Nothing has been sent to him.

## Unresolved problems / next steps (Week 11)

1. Energy/latency optimisation: reward-weight sweeps (β, λ), energy-budget (power-cap) sweep, Joules/frame and energy/bit — the power-cost trade-off is lopsided at the default budget, so the budget sweep is where the optimisation actually bites.
2. SNR-adaptive fidelity switching is NOT learned — open problem for the paper's limitations.
3. Rayleigh-channel MAPPO training/evaluation is Week 12 work.
